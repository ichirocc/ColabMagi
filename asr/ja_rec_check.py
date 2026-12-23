"""録音の確認のノートブックを、公開の音声（FLEURS）を録音に見立てて動かす試験。Colab の公開イメージの中で動かす（asr-ja-rec.yml）。"""
import io
import json
import os
import subprocess
import sys
import tarfile
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = '/content/drive/MyDrive/MagiTranslator_LoRA'
OUT = '/content/drive/MyDrive/MagiASR'
FLEURS = 'https://huggingface.co/datasets/google/fleurs/resolve/main/data/%s/'


def clips(lang, n):
    """FLEURS の dev から、始めの n 本（音声, 正しい文）。全部は落とさず、流しながら取る。"""
    text = {}
    for line in urllib.request.urlopen(FLEURS % lang + 'dev.tsv', timeout=60).read().decode('utf-8').splitlines():
        x = line.split('\t')
        text[x[1]] = x[2]
    out = []
    with urllib.request.urlopen(FLEURS % lang + 'audio/dev.tar.gz', timeout=120) as r, tarfile.open(fileobj=r, mode='r|gz') as tar:
        for m in tar:
            name = os.path.basename(m.name)
            if m.isfile() and name in text:
                out.append((io.BytesIO(tar.extractfile(m).read()).getvalue(), text[name]))
                if len(out) == n:
                    return out
    return out


def record(i, wav, tag):
    """アプリと同じ名前と形（m4a）で置く。"""
    p = f'{REC}/asr_20260101_{i:06d}_{tag}.m4a'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'pipe:0', '-ac', '1', '-ar', '16000', '-c:a', 'aac', '-b:a', '48k', p], input=wav, check=True)
    return os.path.basename(p)


def press():
    """ノートブックのセルを、新しい Python で動かす（Colab のドライブの部品だけは偽物）。clone は手元の写しを使う。"""
    src = ''.join(json.load(open(f'{REPO}/notebooks/ja_recordings.ipynb', encoding='utf-8'))['cells'][1]['source'])
    a = "['git', 'clone', '-q', '--depth', '1', '-b', BRANCH, 'https://github.com/ichirocc/ColabMagi', code]"
    assert src.count(a) == 1
    src = src.replace(a, f"['cp', '-r', '{REPO}', code]")
    stub = ("import sys, types\ng, c, d = types.ModuleType('google'), types.ModuleType('google.colab'), types.ModuleType('google.colab.drive')\n"
            "d.mount = lambda *a, **k: None\nd.flush_and_unmount = lambda: None\nc.drive = d\ng.colab = c\n"
            "sys.modules.update({'google': g, 'google.colab': c, 'google.colab.drive': d})\n")
    r = subprocess.run([sys.executable, '-u', '-c', stub + src], capture_output=True, text=True, cwd='/content')
    print(r.stdout, r.stderr[-3000:], flush=True)
    return r.stdout


def main():
    os.makedirs(REC)
    truth, ja, ne = {}, clips('ja_jp', 10), clips('ne_np', 6)
    for i, (w, t) in enumerate(ja[:7]):
        truth[record(i, w, 'ja')] = t
    for i, (w, t) in enumerate(ne):
        record(100 + i, w, 'ja+ne')
    first = press()
    rows = open(OUT + '/ja_rec.txt', encoding='utf-8').read().splitlines()
    ok = {'1 回目に 13 本': len(rows) == 14, '終わりの印': '✅' in first}
    for i, (w, t) in enumerate(ja[7:]):          # 録音が増えたあとに、もう一度押す
        truth[record(200 + i, w, 'ja')] = t
    second = press()
    rows = [x.split('\t') for x in open(OUT + '/ja_rec.txt', encoding='utf-8').read().splitlines()]
    ok['2 回目は残りの 3 本だけ'] = len(rows) == 17 and '読めた録音 3 本' in second
    ok['どの行も同じ列の数'] = len({len(x) for x in rows}) == 1
    ok['終わりの 2 つの列'] = rows[0][-2:] == ['アプリの判定', 'ネパール語のモデル'] and all(x[-1] and x[-2] for x in rows[1:])
    ok['ネパール語のモデルは、ネパール語の録音にだけ字を書く'] = all((x[-1] != '空') == ('ja+ne' in x[0]) for x in rows[1:])
    full = open(OUT + '/ja_rec.txt', encoding='utf-8').read()
    third = ''
    for n in (1, 2):                             # 終わりの列が 1 つ、または 2 つ無い前の版の結果に、その列だけを足す
        with open(OUT + '/ja_rec.txt', 'w', encoding='utf-8') as f:
            f.write(''.join('\t'.join(x[:-n]) + '\n' for x in rows))
        third += press()
        ok['前の版の結果には、無い列だけを足す（%d 列）' % n] = open(OUT + '/ja_rec.txt', encoding='utf-8').read() == full
    ok['足すだけのときも 16 本'] = third.count('読めた録音 16 本') == 2
    ok['日本語かどうか'] = all(x[4].startswith('ja') == ('ja+ne' not in x[0]) for x in rows[1:])       # ネパール語はヒンディー語と聞くことがある
    sheet = [x.split('\t') for x in open(OUT + '/asr_eval_sheet.tsv', encoding='utf-8').read().splitlines()]
    ok['表は日本語の録音だけ'] = sheet[0] == ['file', 'hyp', 'ref', 'note'] and {x[0] for x in sheet[1:]} == set(truth)
    ok['表の列'] = all(len(x) == 4 for x in sheet)
    ok['画面に文を出さない'] = not any(len(x) > 5 and x in first + second + third for r in rows[1:] for x in r[5:10] + [r[-1].split('(')[0]])
    sys.path.insert(0, REPO)
    from asr.ja_compare import bare
    import difflib
    sim = lambda a, b: difflib.SequenceMatcher(None, bare(a), bare(b)).ratio()  # noqa: E731
    draft = [(x, truth[x[0]]) for x in sheet[1:] if x[2]]
    if draft:                                    # 下書きの正しさの目安（公開の音声なので数字を出してよい）
        print('下書きのある行 %d / %d、正しい文との近さ: 今のモデル %.3f、下書き %.3f' % (len(draft), len(truth), sum(sim(x[1], t) for x, t in draft) / len(draft),
                                                                sum(sim(x[2], t) for x, t in draft) / len(draft)))
    for k, v in ok.items():
        print('OK' if v else 'NG', k)
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == '__main__':
    main()
