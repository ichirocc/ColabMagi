// ページの橋の机上検証（本物のブラウザーで動かす部分）。python3 bigtr/test_bridge_page.py から呼ばれる。文は作り物だけ。
const {chromium} = require('playwright');
const base = process.argv[2];
let bad = 0, count = 0;
function ok(name, cond, more) {
  count++;
  if (cond) console.log('OK  ', name);
  else { bad++; console.log('NG  ', name, more === undefined ? '' : JSON.stringify(more).slice(0, 600)); }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await chromium.launch();
  const open = async (plain) => {
    const page = await browser.newPage();
    await page.goto(base + (plain === 'short' ? '/page-short' : plain ? '/page-plain' : '/page'));
    await page.waitForFunction(() => document.getElementById('magi-bridge').dataset.state === 'ok');
    return page;
  };
  const ctl = (page, o) => page.evaluate(async (o) => (await fetch('/ctl', {method: 'POST', body: JSON.stringify(o || {})})).json(), o || {});
  const call = (page, path, body) => page.evaluate(async ([path, body]) => JSON.parse(await window.magiCallJson(path, JSON.stringify(body))), [path, body]);
  let reqs = 0;
  const prepare = async (page) => {
    await call(page, '/cmd', {v: 1, req: 'r' + (++reqs), cmd: 'prepare', args: {model: 'm1'}, by: 'user'});
    for (let i = 0; i < 100; i++) {
      if ((await call(page, '/health', {v: 1})).ready) return;
      await sleep(20);
    }
    throw new Error('not ready');
  };
  // 同時に送って、それぞれの返りと、かかった時間（ミリ秒）を返す。途中で様子も 1 回聞く
  const burst = (page, rows) => page.evaluate(async (rows) => {
    const t0 = performance.now();
    const ps = rows.map((b) => window.magiCallJson('/translate', JSON.stringify(b)).then((r) => ({r: JSON.parse(r), ms: Math.round(performance.now() - t0)})));
    await new Promise((r) => requestAnimationFrame(r));
    const h0 = performance.now();
    const h = JSON.parse(await window.magiCallJson('/health', JSON.stringify({v: 1})));
    const hms = Math.round(performance.now() - h0);
    return {out: await Promise.all(ps), hms: hms, ready: h.ready, all: Math.round(performance.now() - t0)};
  }, rows);
  const row = (id, text, more) => Object.assign({v: 1, id: id, src: 'ja', tgt: 'ne', text: text}, more || {});

  // ---- 1) 準備の前は、預けずにその場で断られる
  let page = await open(false);
  let r = await call(page, '/translate', row('z0', 'はい'));
  ok('準備の前は not_ready がすぐ返る', r.error === 'not_ready' && r.id === 'z0', r);
  await prepare(page);
  ok('印に重ねて訳す形と出る', await page.evaluate(() => document.getElementById('magi-bridge').dataset.overlap) === '1');

  // ---- 2) 同時に届いた 3 文（1 文 1 秒）が重なって訳される。その間も様子の問い合わせはすぐ返る
  const three = ['あ', 'い', 'う'].map((c, i) => row('a' + i, c.repeat(50)));
  let b = await burst(page, three);
  let c = await ctl(page);
  ok('3 文とも自分の番号と訳で返る', b.out.every((o, i) => o.r.id === 'a' + i && o.r.text === '[ja>ne]' + three[i].text && o.r.model === 'm1' && Array.isArray(o.r.used)), b.out);
  ok('3 文が重なって訳される（1 文ずつなら 3 秒）', b.all < 1900 && c.most >= 3, {all: b.all, most: c.most});
  ok('訳している間も様子はすぐ返る', b.ready === true && b.hms < 400, b.hms);
  await sleep(500);
  let c2 = await ctl(page);
  await sleep(700);
  let c3 = await ctl(page);
  ok('訳し終えたら、仲立ちに訳の控えが残らない', c3.held === 0 && c3.done === 0 && c3.inflight === 0, c3);
  ok('待つ文が無くなったら、取りに行くのをやめる', c3.n['/cmd:pending'] === c2.n['/cmd:pending'], [c2.n, c3.n]);
  ok('取りに行く回数は限られる（1 秒に 10 回まで）', c3.n['/cmd:pending'] >= 2 && c3.n['/cmd:pending'] <= 20, c3.n);

  // ---- 3) 同じ文の送り直し: 訳している最中なら同じ訳を待ち、訳し終えたあとなら同じ返りをすぐ返す。訳すのは 1 回
  const again = await page.evaluate(async (body) => {
    const p1 = window.magiCallJson('/translate', body);
    await new Promise((r) => setTimeout(r, 150));
    const p2 = window.magiCallJson('/translate', body);
    const both = await Promise.all([p1, p2]);
    const t = performance.now();
    const p3 = await window.magiCallJson('/translate', body);
    return {r1: both[0], r2: both[1], r3: p3, ms3: Math.round(performance.now() - t)};
  }, JSON.stringify(row('c1', 'か'.repeat(30))));
  c = await ctl(page);
  ok('送り直しに同じ返りが返る', again.r1 === again.r2 && again.r2 === again.r3 && JSON.parse(again.r1).text === '[ja>ne]' + 'か'.repeat(30), again);
  ok('訳し終えた文の送り直しはすぐ返り、訳し直さない', again.ms3 < 60 && c.calls.filter((x) => x === 'か'.repeat(30)).length === 1, [again.ms3, c.calls.length]);

  // ---- 4) 断り: 言語・長さ・形の合わない文は、その場で返る。重ねられる数（8）を超えた長い文だけ busy
  r = await call(page, '/translate', row('e1', 'はい', {tgt: 'xx'}));
  ok('知らない言語は lang', r.error === 'lang' && r.id === 'e1', r);
  r = await call(page, '/translate', row('e2', 'あ'.repeat(2001)));
  ok('長すぎる文は too_long', r.error === 'too_long', r);
  r = await call(page, '/translate', {v: 1, id: 'e3', src: 'ja', tgt: 'ne'});
  ok('文の無い頼みは bad_request', r.error === 'bad_request', r);
  b = await burst(page, Array.from({length: 9}, (_, i) => row('f' + i, 'さ'.repeat(61))));
  const busy = b.out.filter((o) => o.r.error === 'busy'), done = b.out.filter((o) => typeof o.r.text === 'string');
  ok('9 文目だけ busy で、8 文は訳される', busy.length === 1 && done.length === 8 && busy[0].ms < 600 && (await ctl(page)).window === 8, b.out.map((o) => [o.r.error || 'ok', o.ms]));

  // ---- 5) 前の文（参考）は、訳す係まで届く
  const hist = [{src: 'ja', text: 'お茶をどうぞ', tgt: 'ne', out: 'चिया लिनुहोस्'}];
  r = await call(page, '/translate', row('h1', 'どうも', {history: hist}));
  c = await ctl(page);
  const h0 = (c.extras['どうも'].history || [])[0] || {};
  ok('前の文が訳す係へ渡り、使ったと返る', c.extras['どうも'].history.length === 1 && ['src', 'text', 'tgt', 'out'].every((k) => h0[k] === hist[0][k]) &&
     JSON.stringify(r.used) === '["history"]', [r, c.extras['どうも']]);

  // ---- 6) アプリが自分で預ける形（async と seq つき）は、包まずそのまま通す
  r = await call(page, '/translate', row('g1', 'はい', {async: true, seq: 5}));
  ok('アプリが預ける形はそのまま', r.state === 'accepted' && r.seq === 5, r);
  await sleep(200);
  r = await call(page, '/cmd', {v: 1, req: 'r' + (++reqs), cmd: 'pending', by: 'app', args: {got: []}});
  ok('その訳は pending で取れる', r.results.length === 1 && r.results[0].id === 'g1', r);
  await call(page, '/cmd', {v: 1, req: 'r' + (++reqs), cmd: 'pending', by: 'app', args: {got: [5]}});

  // ---- 7) 訳している途中で止める: 待っている文は not_ready ですぐ返る
  const stopped = await page.evaluate(async (rows) => {
    const t0 = performance.now();
    const ps = rows.map((b) => window.magiCallJson('/translate', JSON.stringify(b)).then((r) => ({r: JSON.parse(r), ms: Math.round(performance.now() - t0)})));
    await new Promise((r) => setTimeout(r, 300));
    const s = JSON.parse(await window.magiCallJson('/cmd', JSON.stringify({v: 1, req: 'stop1', cmd: 'stop', by: 'user', args: {}})));
    const at = Math.round(performance.now() - t0);
    return {out: await Promise.all(ps), bye: s.bye, at: at};
  }, [row('s1', 'た'.repeat(100)), row('s2', 'ち'.repeat(100))]);
  ok('止める合図は、訳を待たずに通る', stopped.bye === true && stopped.at < 800, stopped.at);
  ok('待っていた文は not_ready で返る', stopped.out.every((o) => o.r.error === 'not_ready' && o.ms < stopped.at + 600), stopped.out);
  await page.close();

  // ---- 8) 仲立ちが作り直された（別の起動）: 待っていた文は not_ready
  await ctl(page = await open(false), {fresh: true});
  await prepare(page);
  const swapped = await page.evaluate(async (body) => {
    const t0 = performance.now();
    const p = window.magiCallJson('/translate', body);
    await new Promise((r) => setTimeout(r, 200));
    await fetch('/ctl', {method: 'POST', body: JSON.stringify({fresh: true})});
    return {r: JSON.parse(await p), ms: Math.round(performance.now() - t0)};
  }, JSON.stringify(row('w1', 'な'.repeat(100))));
  ok('別の起動に替わったら not_ready で返る', swapped.r.error === 'not_ready' && swapped.ms < 1200, swapped);

  // ---- 9) カーネルが答えなくなった: 待っていた文は internal ですぐ返り、聞き続けない
  await prepare(page);
  const dead = await page.evaluate(async (body) => {
    const t0 = performance.now();
    const p = window.magiCallJson('/translate', body);
    await new Promise((r) => setTimeout(r, 200));
    await fetch('/ctl', {method: 'POST', body: JSON.stringify({dead: true})});
    return {r: JSON.parse(await p), ms: Math.round(performance.now() - t0)};
  }, JSON.stringify(row('d1', 'に'.repeat(100))));
  ok('カーネルが答えないときは internal で返る', dead.r.error === 'internal' && dead.ms < 1200, dead);
  r = await call(page, '/translate', row('d2', 'はい'));
  ok('その間の新しい文も internal（アプリは端末の中で訳す）', r.error === 'internal', r);
  await ctl(page, {dead: false});
  await sleep(2300);
  r = await call(page, '/translate', row('d3', 'はい'));
  ok('カーネルが戻れば、また訳せる', r.text === '[ja>ne]はい', r);
  await page.close();

  // ---- 10) 画面が作り直された: 前の画面が預けたまま取りに来なかった訳は、新しい画面が片づける
  await ctl(page = await open(false), {fresh: true});
  await prepare(page);
  await page.evaluate((body) => { window.magiCallJson('/translate', body); }, JSON.stringify(row('o1', 'ぬ'.repeat(40))));
  await sleep(150);
  await page.close();
  await sleep(1100);
  page = await open(false);
  c = await ctl(page);
  ok('取りに来なかった訳が仲立ちに残っている（前提）', c.held === 1, c);
  r = await call(page, '/translate', row('o2', 'はい'));
  await sleep(500);
  c = await ctl(page);
  ok('新しい画面が片づけ、自分の文は訳される', r.text === '[ja>ne]はい' && c.held === 0, [r, c.held]);
  await page.close();

  // ---- 11) 重ねない形（これまでの形）: 1 文ずつ訳し、その間は様子も待たされる（比べるための土台）
  await ctl(page = await open(true), {fresh: true});
  await prepare(page);
  ok('印に重ねない形と出る', await page.evaluate(() => document.getElementById('magi-bridge').dataset.overlap) === '0');
  b = await burst(page, three.map((x) => Object.assign({}, x, {id: 'p' + x.id})));
  c = await ctl(page);
  ok('重ねない形でも 3 文とも訳される', b.out.every((o) => typeof o.r.text === 'string'), b.out);
  ok('重ねない形は 1 文ずつ（約 3 秒）で、様子も待たされる', b.all > 2700 && c.most === 1 && b.hms > 800, {all: b.all, most: c.most, hms: b.hms});
  await page.close();

  // ---- 12) 逃げ道: 預けた文の訳が 2 文続けて取れなかったら、その画面ではこれまでの形（返りを待つ）へ戻す
  await ctl(page = await open('short'), {fresh: true});           // 訳を待つ上限を 0.7 秒にした画面（本物は 60 秒）
  await prepare(page);
  r = await call(page, '/translate', row('q0', 'はい'));
  ok('逃げ道の前は、預ける形で訳される', r.text === '[ja>ne]はい' && typeof r.seq === 'number', r);
  r = await call(page, '/translate', row('q-late', 'む'.repeat(60)));                     // 1.2 秒かかる文: 待ちきれない（1 文だけ）
  await sleep(900);
  c = await ctl(page);
  ok('待つのをやめた文の訳は、あとから仲立ちに届く（前提）', r.error === 'expired' && c.held === 1, [r, c.held]);
  r = await call(page, '/translate', row('q-next', 'はい'));
  c = await ctl(page);
  ok('次の文のついでに、待つのをやめた文の訳を片づける', r.text === '[ja>ne]はい' && typeof r.seq === 'number' && c.held === 0, [r, c.held]);
  b = await burst(page, [row('q1', 'ま'.repeat(100)), row('q2', 'み'.repeat(100))]);      // 2 秒かかる文が 2 つ: どちらも待ちきれない
  ok('待ちきれなかった文は expired で返る', b.out.every((o) => o.r.error === 'expired' && o.ms < 1500), b.out);
  await sleep(2200);
  r = await call(page, '/translate', row('q3', 'はい'));
  ok('2 文続いたあとは、これまでの形で訳される', r.text === '[ja>ne]はい' && r.seq === undefined, r);
  ok('逃げ道を使ったことが、画面の印に残る', await page.evaluate(() => document.getElementById('magi-bridge').dataset.overlap) === 'lost');
  await page.close();

  await browser.close();
  console.log('bridge page: ' + count + ' 件中 ' + bad + ' 件が NG');
  process.exit(bad ? 1 : 0);
})().catch((e) => { console.log('NG   例外', String(e && e.stack || e)); process.exit(1); });
