import gzip
"""PLaMo 3 Translate 0.8B — Clean-Slate Reboot v1 Pipeline v21 (33,333 Corpus + 3-Phase LoRA/CPO SFT-Aligned + Smart Loop + Blind 1,841 Safety Gate).

[ColabMagi 2026-12-18] 数字・禁止の忠実性: 学習データをゲートと同じ基準で除外＋CPO に対照ペアを追加、ゲートは落ちた問題の一覧を保存。
"""

DEFAULT_WORK_DIR = '/content/drive/MyDrive/MagiTranslator_LoRA'
DEFAULT_EXTRACT_DIR = '/content/magi_data'
DEFAULT_OUT_DIR = '/content'


def _fix_plamo_kv_class(cls) -> None:
    """[ColabMagi 2026-12-18] transformers 5.2x の generate はキャッシュを `cache=` で渡すが、PLaMo-3 の remote code
    (81cf269) は `past_key_values` しか見ない → 2トークン目以降キャッシュ無しで1トークンだけ入力され、出力が壊れる
    （「彼は彼は彼は…」）。そのため KV キャッシュ検査が毎回失敗し、推論が無キャッシュ(数倍遅い)になっていた。
    `cache` を `past_key_values` に渡し直す。署名は保つ（generate の引数検査が署名を見るため）。"""
    import functools
    orig = getattr(cls, 'prepare_inputs_for_generation', None)
    if orig is None or getattr(orig, '_magi_kv_fix', False) or 'plamo' not in (cls.__module__ or '').lower():
        return

    @functools.wraps(orig)
    def fixed(self, input_ids, past_key_values=None, *args, **kwargs):
        if past_key_values is None and kwargs.get('cache') is not None:
            past_key_values = kwargs.pop('cache')
        return orig(self, input_ids, past_key_values, *args, **kwargs)
    fixed._magi_kv_fix = True
    cls.prepare_inputs_for_generation = fixed


def _install_plamo_kv_fix() -> None:
    """AutoModelForCausalLM.from_pretrained が返すモデルのクラスに上の修正を当てる（PEFT で包む前に当たる）。何度呼んでもよい。"""
    try:
        import transformers
    except ImportError:
        return
    A = transformers.AutoModelForCausalLM
    if getattr(A.from_pretrained, '_magi_kv_hook', False):
        return
    orig = A.from_pretrained.__func__

    def _fp(klass, *a, **kw):
        m = orig(klass, *a, **kw)
        try:
            _fix_plamo_kv_class(type(m))
        except Exception as e:  # 失敗しても従来どおり（推論前の検査が無キャッシュに落とす）
            print(f'⚠️ KVキャッシュ修正を当てられません（無キャッシュで続行）: {e}')
        return m
    _fp._magi_kv_hook = True
    A.from_pretrained = classmethod(_fp)


def _load_rules_cfg(work_dir: str):
    import json, os
    rules_path = os.path.join(work_dir, 'reboot_v2_rules.json')
    assert os.path.exists(rules_path), f'❌ 設定・ルール定義ファイルが見つかりません: {rules_path}'
    with open(rules_path, encoding='utf-8') as f:
        cfg = json.load(f)
    form = str((cfg.get('pipeline') or {}).get('prompt_form', 'train'))
    assert form in ('train', 'app'), f'❌ pipeline.prompt_form は train か app です: {form}'
    _PROMPT['form'] = form
    _PROMPT['ne_numbers'] = bool((((cfg.get('stat_eval') or {}).get('blind_promotion_gate') or {}).get('app_preprocess') or {}).get('ne_numbers', True))
    return cfg


# [ColabMagi 2026-12-22] 学習と判定で使うプロンプトの形（rules pipeline.prompt_form。_load_rules_cfg が読むたびに入れる）。
# 'train' = 今までの簡略形。'app' = アプリが実際に送る形（MagiTranslator jane/PlamoPrompt.java。公式 PFML3 と同じで、原文の言語と
# 日本語の丁寧体の指定が付き、用語集は index/item の印で並べる）。今までの学習はアプリが一度も送らない形で行っていた
_PROMPT = {'form': 'train', 'ne_numbers': True}


class _PhaseProfiler:
    def __init__(self, stage_name: str):
        import time
        self.stage_name = stage_name
        self.t_start = time.perf_counter()
        self.t_last = self.t_start
        self.records = []

    def mark(self, label: str):
        import time
        now = time.perf_counter()
        dt = now - self.t_last
        self.t_last = now
        self.records.append((label, dt))
        print(f'   ⏱️ [{self.stage_name}] {label}: {dt:.2f}s')
        return dt

    def summary(self):
        import time
        total = max(1e-6, time.perf_counter() - self.t_start)
        top = sorted(self.records, key=lambda x: x[1], reverse=True)
        print(f'📊 [{self.stage_name}] 所要時間合計: {total:.2f}s | ボトルネック上位:')
        for lbl, dt in top[:5]:
            print(f'      - {lbl}: {dt:.2f}s ({dt * 100.0 / total:.1f}%)')
        return {'total_sec': round(total, 2), 'phases': {lbl: round(dt, 2) for lbl, dt in self.records}}


def _is_holdout_key(sl: str, tl: str, src_txt: str) -> bool:
    import hashlib
    key = f"{sl}|{tl}|{src_txt.strip()}"
    h = int(hashlib.md5(key.encode('utf-8')).hexdigest()[:8], 16)
    return (h % 20) == 0


# [ColabMagi 2026-12-18] ne->ja: 原文のネパール語の数詞（11〜99）が訳に算用数字で入っているかを確かめる（ゲートの t1_numbers）。
#   2〜10 は日本語で漢数字（二人・三回）や時刻換算（दुई बजे→14時）になるため対象外。सय/हजार と組む数・「बजे」（時刻）の前の数も対象外。
_NE_NUM_WORDS_11_99 = {2:'दुई',3:'तीन',4:'चार',5:'पाँच',7:'सात',8:'आठ',10:'दस|दश',
11:'एघार',12:'बाह्र',13:'तेह्र',14:'चौध',15:'पन्ध्र',16:'सोह्र',17:'सत्र',18:'अठार',19:'उन्नाइस|उन्नाईस',20:'बीस',
21:'एक्काइस|एक्काईस',22:'बाइस|बाईस',23:'तेइस|तेईस',24:'चौबीस',25:'पच्चीस',26:'छब्बीस',27:'सत्ताइस|सत्ताईस',28:'अठ्ठाइस|अठ्ठाईस|अट्ठाइस',29:'उनन्तीस',30:'तीस',
31:'एकतीस',32:'बत्तीस',33:'तेत्तीस',34:'चौंतीस|चौँतीस',35:'पैंतीस|पैँतीस',36:'छत्तीस',37:'सैंतीस|सैँतीस',38:'अठतीस|अड्तीस',39:'उनन्चालीस',40:'चालीस',
41:'एकचालीस',42:'बयालीस',43:'त्रिचालीस',44:'चवालीस',45:'पैंतालीस|पैँतालीस',46:'छयालीस',47:'सतचालीस',48:'अठचालीस',49:'उनन्चास',50:'पचास',
51:'एकाउन्न',52:'बाउन्न',53:'त्रिपन्न',54:'चउन्न',55:'पचपन्न',56:'छपन्न',57:'सन्ताउन्न',58:'अन्ठाउन्न',59:'उनन्साठी',60:'साठी',
61:'एकसट्ठी',62:'बयसट्ठी',63:'त्रिसट्ठी',64:'चौंसट्ठी|चौँसट्ठी',65:'पैंसट्ठी|पैँसट्ठी',66:'छयसट्ठी',67:'सतसट्ठी',68:'अठसट्ठी',69:'उनन्सत्तरी',70:'सत्तरी',
71:'एकहत्तर',72:'बहत्तर',73:'त्रिहत्तर',74:'चौहत्तर',75:'पचहत्तर',76:'छयहत्तर',77:'सतहत्तर',78:'अठहत्तर',79:'उनासी',80:'असी',
81:'एकासी',82:'बयासी',83:'त्रियासी',84:'चौरासी',85:'पचासी',86:'छयासी',87:'सतासी',88:'अठासी',89:'उनान्नब्बे',90:'नब्बे',
91:'एकान्नब्बे',92:'बयान्नब्बे',93:'त्रियान्नब्बे',94:'चौरान्नब्बे',95:'पन्चानब्बे',96:'छयान्नब्बे',97:'सन्तान्नब्बे',98:'अन्ठान्नब्बे',99:'उनान्सय'}


def _ne_numword_missing(src: str, gen: str):
    """原文にある 11〜99 の数詞のうち、訳に数字で出てこないものを返す（30 は「3割」も可）。"""
    import re
    dev = '\\u0900-\\u097F'
    g = gen.translate(str.maketrans('０１２３４５６７８９', '0123456789'))
    miss = []
    for n, w in _NE_NUM_WORDS_11_99.items():
        if n < 11:
            continue
        pat = r'(?<![%s])(?<!सय )(?<!हजार )(?:%s)(?![%s])(?! सय)(?! हजार)(?! लाख)(?! बजे)' % (dev, w, dev)
        if not re.search(pat, src):
            continue
        if re.search(r'(?<![0-9])%d(?![0-9])' % n, g):
            continue
        if n % 10 == 0 and re.search(r'(?<![0-9])%d割' % (n // 10), g):
            continue
        miss.append(n)
    return miss


def _src_word_hit(word: str, text: str, word_boundary: bool) -> bool:
    """src_any の一致。word_boundary=True なら前後がデーヴァナーガリー文字でないときだけ一致
    （[ColabMagi 2026-12-18] तीस(30) が पैंतीस(35) の中に部分一致して 35 の正訳を落としていた誤判定の修正）。"""
    import re
    if not word_boundary:
        return word in text
    return re.search(r'(?<![\u0900-\u097F])' + re.escape(word) + r'(?![\u0900-\u097F])', text) is not None


CARE_REF_FILE = 'eval_benchmark_care_ref_200.jsonl'


def _rule_matches(rule: dict, sl: str, tl: str, src_txt: str, gen_txt: str) -> bool:
    import re
    if rule.get('sl') and rule['sl'] != sl:
        return False
    if rule.get('tl') and rule['tl'] != tl:
        return False
    if rule.get('check') == 'ne_number_words':
        return bool(_ne_numword_missing(src_txt, gen_txt))
    src_any = rule.get('src_any')
    if src_any and not any(_src_word_hit(w, src_txt, rule.get('src_word_boundary', False)) for w in src_any):
        return False
    src_regex = rule.get('src_regex')  # [Drive 12-19 準拠] 原文を正規表現で絞る（数詞 15〜99・साढे/लाख など 89 ルール）
    if src_regex and not re.search(src_regex, src_txt):
        return False
    g_low = gen_txt.lower()
    checks = []
    if 'gen_none' in rule:
        checks.append(not any(w in gen_txt for w in rule['gen_none']))
    if 'gen_none_ci' in rule:
        checks.append(not any(w in g_low for w in rule['gen_none_ci']))
    if 'gen_any' in rule:
        checks.append(any(w in gen_txt for w in rule['gen_any']))
    if 'gen_any_ci' in rule:
        checks.append(any(w in g_low for w in rule['gen_any_ci']))
    if 'gen_regex' in rule:
        checks.append(bool(re.search(rule['gen_regex'], gen_txt)))
    if 'gen_none_regex' in rule:  # [Drive 12-19 夜 準拠] 例: न〜नुहोस् を禁止表現として認める
        checks.append(not bool(re.search(rule['gen_none_regex'], gen_txt)))
    if 'gen_regex_ci' in rule:
        checks.append(bool(re.search(rule['gen_regex_ci'], g_low)))
    if not checks:
        return False
    return any(checks) if rule.get('match_mode') == 'or' else all(checks)


# ---------------------------------------------------------------------------
# [Drive 12-19 版から移植] 禁止文・数字の判定（ネパール語数詞・特殊表現を含む）、モデル自身の誤訳の判定、
# Dev159 の禁止/数字を実際に訳させて数える CPO 採否チェック、CPO ファイルの rejected をモデルの誤訳に差し替える処理。
# ---------------------------------------------------------------------------
import re

_PROHIB_PAT_RE = re.compile(
    r'(?:てはいけない|てはなりません|てはいけません|禁止|ないでください|しないで|ないように|'
    r'नु\s*हुँदैन|नुहुँदैन|नगर्नुहोस्|नगर्नु|मनाही|'
    r'không\s+được|đừng|cấm|tránh)',
    re.IGNORECASE,
)
_NUM_AND_NE_SPECIAL_RE = re.compile(
    r'(?:[0-9०-९]|'
    r'(?<![ऀ-ॿ])(?:'
    r'पन्ध्र|उन्नाइस|उन्नाईस|बीस|बिस|पच्चीस|पच्चिस|उनन्तीस|उनान्तीस|उन्तीस|'
    r'तीस|एकतीस|एक्तीस|बत्तीस|तेत्तीस|तैंतीस|चौंतीस|पैंतीस|छत्तीस|सैंतीस|अठतीस|अड़तीस|अडतीस|उनन्चालीस|उनान्चालीस|उन्चालीस|'
    r'चालीस|चालिस|पैंतालीस|पैंतालिस|पैँतालीस|उनन्चास|उनान्चास|उन्चास|'
    r'पचास|पचपन्न|उनन्साठी|उनान्साठी|उन्साठी|साठी|साठ्ठी|पैंसठ्ठी|पैँसठ्ठी|पैंसठी|'
    r'उनन्सत्तरी|उनान्सत्तरी|उन्सत्तरी|सत्तरी|सत्तरि|पचहत्तर|उनासी|उनाअसी|उन्यासी|'
    r'असी|अस्सी|पचासी|उनान्नब्बे|उनानब्बे|नब्बे|पन्चानब्बे|पन्चानबे|उनान्सय|उनानसय|'
    r'साढे|सवा|पौने|डेढ|अढाई|अढाइ|लाख|करोड|दर्जन'
    r')(?![ऀ-ॿ]))'
)


def _is_prohibition_or_number_row(row: dict) -> bool:
    """Phase 2 仕上げ強化・CPO評価対象用の禁止文・数字（ネパール語数詞/特殊表現含む）判定。"""
    s = str(row.get('source', row.get('src', '')) or '')
    t = str(row.get('target', row.get('chosen', '')) or '')
    both = f'{s} {t}'
    return bool(_PROHIB_PAT_RE.search(both) or _NUM_AND_NE_SPECIAL_RE.search(both))


def _extract_ascii_nums(text: str) -> list:
    if not text:
        return []
    trans = str.maketrans('०१२३४५६७८९０１２３４５６７８９', '01234567890123456789')
    return re.findall(r'[0-9]+(?:\.[0-9]+)?', str(text).translate(trans))


def _is_model_output_erroneous(sl: str, tl: str, src: str, chosen: str, pred: str, cfg: dict) -> bool:
    """モデル自身の訳 pred が chosen と異なる明確な誤訳かを判定（On-policy Hard-Negative 選別用）。"""
    p = (pred or '').strip()
    c = (chosen or '').strip()
    if not p or p == c:
        return False
    ng_strict = tuple(cfg.get('data_prep', {}).get('ng_ne_strict', []))
    if tl == 'ne' and any(ng in p for ng in ng_strict):
        return True
    for ir in cfg.get('audit_inversion_rules', []):
        if _rule_matches(ir, sl, tl, src, p):
            return True
    for sr in cfg.get('semantic_weakness_rules', []):
        if _rule_matches(sr, sl, tl, src, p):
            return True
    if re.search(r'[0-9]', src) and not re.search(r'[0-9०-९]', p):
        return True
    if (
        p == src.strip()
        or '<|plamo:' in p
        or (tl == 'ne' and re.search(r'[ぁ-んァ-ヶ一-龥]', p))
        or (tl == 'vi' and re.search(r'[ぁ-んァ-ヶ一-龥ऀ-ॿ]', p))
        or (tl == 'ja' and re.search(r'[ऀ-ॿ]', p))
    ):
        return True
    c_nums = _extract_ascii_nums(c)
    if c_nums:
        p_nums = _extract_ascii_nums(p)
        if p_nums != c_nums:
            return True
    if _PROHIB_PAT_RE.search(c) and not _PROHIB_PAT_RE.search(p):
        return True
    return False


def _score_prohib_and_num_errors(model, tokenizer, eval_items: list, cfg: dict, init_bs: int = 16, max_new_toks: int = 128) -> dict:
    """禁止文エラー・数字エラーに特化した軽量生成評価（Phase 3 CPO 採用ゲート用）。"""
    if not eval_items:
        return {'n': 0, 'prohib_errs': 0, 'num_errs': 0, 'total_errs': 0}
    tag_id = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
    stop_ids = list({tid for tid in [tokenizer.eos_token_id, tag_id] if tid is not None and tid >= 0})
    prompts = [_build_pfml3_prefix({'src_lang': it['sl'], 'tgt_lang': it['tl'], 'source': it['src']}) for it in eval_items]
    was_training = model.training
    model.eval()
    try:
        gens = _translate_batched_safe(
            model, tokenizer, prompts, stop_ids,
            init_bs=init_bs, max_new_toks=max_new_toks,
            label='CPO-Gate(禁止/数字)', log_every=max(50, len(prompts)),
        )
    finally:
        if was_training:
            model.train()
    audit_inv = cfg.get('audit_inversion_rules', [])
    sem_rules = cfg.get('semantic_weakness_rules', [])
    prohib_errs = 0
    num_errs = 0
    for it, gen in zip(eval_items, gens):
        sl, tl, s = it['sl'], it['tl'], it['src']
        p_hit = any('prohibition_flip' in ir.get('reason', '') and _rule_matches(ir, sl, tl, s, gen) for ir in audit_inv)
        p_hit = p_hit or any('prohibition_flip' in sr.get('domain', '') and _rule_matches(sr, sl, tl, s, gen) for sr in sem_rules)
        n_hit = bool(re.search(r'[0-9]', s) and not re.search(r'[0-9०-९]', gen))
        n_hit = n_hit or any(sr.get('domain') == 't1_numbers' and _rule_matches(sr, sl, tl, s, gen) for sr in sem_rules)
        if p_hit:
            prohib_errs += 1
        if n_hit:
            num_errs += 1
    return {
        'n': len(eval_items),
        'prohib_errs': prohib_errs,
        'num_errs': num_errs,
        'total_errs': prohib_errs + num_errs,
    }


def _build_on_policy_cpo_rows(model, tokenizer, cpo_rows: list, cfg: dict, init_bs: int = 16, max_new_toks: int = 128):
    """モデル自身の現在出力から実際の誤訳を抽出し、CPO の rejected 側へ差し替える（On-policy Hard-Negative）。"""
    if not cpo_rows or cfg is None:
        return list(cpo_rows), {'total': len(cpo_rows), 'replaced': 0, 'kept_curated': len(cpo_rows)}
    tag_id = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
    stop_ids = list({tid for tid in [tokenizer.eos_token_id, tag_id] if tid is not None and tid >= 0})
    prompts = [_build_pfml3_prefix(r, drop_glossary=True) for r in cpo_rows]
    was_training = model.training
    model.eval()
    try:
        preds = _translate_batched_safe(
            model, tokenizer, prompts, stop_ids,
            init_bs=init_bs, max_new_toks=max_new_toks,
            label='CPO-OnPolicy誤訳採取', log_every=max(100, len(prompts) // 2),
        )
    finally:
        if was_training:
            model.train()
    out_rows = []
    replaced = 0
    for r, pred in zip(cpo_rows, preds):
        nr = dict(r)
        _err = _is_model_output_erroneous(r['src_lang'], r['tgt_lang'], r['source'], r['chosen'], pred, cfg)
        if not _err and r.get('expect') and (pred or '').strip() and pred.strip() != r['chosen'].strip():
            try:  # [ColabMagi 2026-12-21] 正しい訳に必ず入る表現（例: 3時45分・水曜）が訳に無ければ誤り
                _err = not any(re.search(x, pred) for x in r['expect'])
            except re.error:
                _err = False
        if _err:
            nr['rejected'] = pred.strip()
            nr['on_policy'] = True
            replaced += 1
        else:
            nr['on_policy'] = False
        out_rows.append(nr)
    return out_rows, {'total': len(cpo_rows), 'replaced': replaced, 'kept_curated': len(cpo_rows) - replaced}


# ---------------------------------------------------------------------------
# [ColabMagi 2026-12-18] 忠実性（数字・禁止）: ゲートの num_miss / prohibition_flip と同じ基準を学習側にも適用する。
# v2 の不合格はほぼ「数字落ち(num_miss/t1_numbers)」と「禁止文の反転(prohibition_flip_ne＝致命エラーの全件)」なので、
#   1) 学習データからゲート基準で落ちる行（数字が消えた訳・禁止が消えた訳）を除き、全角数字を半角にそろえる
#   2) CPO に「正しい訳 vs 数字を落とした/漢数字にした/禁止を外した訳」の対照ペアを足して、そこを狙って直す
# ---------------------------------------------------------------------------
_FW_DIGITS = str.maketrans('０１２３４５６７８９', '0123456789')
_JA_PROHIBIT_RE = r'てはいけ|ではいけ|てはなりません|ないでください|ないで下さい|禁止|てはだめ|てはダメ|ちゃだめ|ちゃダメ'
# 禁止表現 → 反転させた表現（CPO の rejected を作るためだけに使う）
_NEG_SWAPS = {
    'ne': [('हुँदैन', 'हुन्छ'), ('नगर्नुहोस्', 'गर्नुहोस्'), ('मनाही', 'अनुमति'), ('निषेध', 'अनुमति')],
    'vi': [('Không được', 'Được'), ('không được', 'được'), ('Đừng', 'Hãy'), ('đừng', 'hãy'),
           ('Cấm', 'Cho phép'), ('cấm', 'cho phép')],
}


def _norm_digits(txt: str) -> str:
    return txt.translate(_FW_DIGITS)


def _prohibition_markers(inv_rules, tl: str):
    """ゲートの prohibition_flip ルールが「訳にあるべき」とする語（tl 別）。"""
    out = []
    for ir in inv_rules or []:
        if 'prohibition_flip' in str(ir.get('reason', '')) and ir.get('tl') == tl:
            out += list(ir.get('gen_none', [])) + list(ir.get('gen_none_ci', []))
    return out


def _faithfulness_issue(sl: str, tl: str, src: str, tgt: str, inv_rules) -> str:
    """ゲートと同じ基準で落ちる訳なら理由を返す（num_miss / prohibition_flip_*）。問題なければ ''。"""
    import re
    if re.search(r'[0-9]', src) and not re.search(r'[0-9०-९]', tgt):
        return 'num_miss'
    for ir in inv_rules or []:
        if 'prohibition_flip' in str(ir.get('reason', '')) and _rule_matches(ir, sl, tl, src, tgt):
            return ir['reason']
    return ''


def _int_to_kanji(n: int) -> str:
    digs = '〇一二三四五六七八九'
    if n == 0:
        return digs[0]
    out = ''
    q, n = divmod(n, 10000)
    if q:
        out += _int_to_kanji(q) + '万'
    for u, ch in ((1000, '千'), (100, '百'), (10, '十')):
        q, n = divmod(n, u)
        if q:
            out += ('' if q == 1 else digs[q]) + ch
    if n:
        out += digs[n]
    return out


def _synth_contrast_pair(row: dict, inv_rules):
    """1行から (kind, rejected) を作る。作れなければ None。chosen は row['target'] のまま。"""
    import re
    sl, tl, s, t = row['src_lang'], row['tgt_lang'], row['source'], row['target']
    # 禁止の反転（ja->ne / ja->vi）
    if sl == 'ja' and tl in _NEG_SWAPS and re.search(_JA_PROHIBIT_RE, s):
        marks = _prohibition_markers(inv_rules, tl)
        t_low = t.lower()
        # ne は「〜नु हुँदैन」に統一（v2.2 データの方針。न〜नुहोस् は CPO で不正解側なので正解には使わない）
        if tl == 'ne' and 'हुँदैन' not in t:
            marks = []
        if marks and any(m in t or m.lower() in t_low for m in marks):
            rej = t
            for a, b in _NEG_SWAPS[tl]:
                rej = rej.replace(a, b)
            r_low = rej.lower()
            if rej != t and not any(m in rej or m.lower() in r_low for m in marks):
                return (f'prohibition_{tl}', rej)
    # 数字（訳に算用数字があるもの）
    if tl == 'ja' and re.search(r'[0-9]', t):
        runs = re.findall(r'[0-9]+', t)
        if all(len(x) <= 8 for x in runs):
            rej = re.sub(r'[0-9]+', lambda m: _int_to_kanji(int(m.group(0))), t)
            if rej != t and not re.search(r'[0-9０-９]', rej):
                return ('digits_ja_kanji', rej)
    if tl in ('ne', 'vi') and re.search(r'[0-9]', s) and re.search(r'[0-9०-९]', t):
        rej = re.sub(r'[0-9०-९]+(?:[.,:/][0-9०-९]+)*', '', t)
        rej = re.sub(r'\s{2,}', ' ', rej).strip()
        if rej and rej != t and len(rej) >= 0.5 * len(t) and not re.search(r'[0-9०-९]', rej):
            return (f'digits_{tl}_dropped', rej)
    return None


_NE_NUM_WORDS = {'1': 'एक', '2': 'दुई', '3': 'तीन', '4': 'चार', '5': 'पाँच', '6': 'छ', '7': 'सात',
                 '8': 'आठ', '9': 'नौ', '10': 'दस'}


def _synth_contrast_pairs_extra(row: dict):
    """ゲート Blind で実際に出た誤り形の対照ペア（2026-12-18 Kaggle v2.2 ゲート分析）。
    - prohibition_ne_imperative: 「Xनु हुँदैन」→「नXनुहोस्」（意味は禁止だがゲートは不合格。方針でも不正解形）
    - digits_ne_words: 訳中の 1〜10 の算用数字 → ネパール語の数詞（「2人」→「दुई जना」で num_miss）"""
    import re
    sl, tl, s, t = row['src_lang'], row['tgt_lang'], row['source'], row['target']
    out = []
    if sl == 'ja' and tl == 'ne' and re.search(_JA_PROHIBIT_RE, s) and 'हुँदैन' in t:
        rej = re.sub(r'(?<![\u0900-\u097F])([\u0900-\u097F]+?)नु\s*हुँदैन', lambda m: 'न' + m.group(1) + 'नुहोस्', t)
        if rej != t and 'हुँदैन' not in rej:
            out.append(('prohibition_ne_imperative', rej))
    if sl == 'ja' and tl == 'ne' and re.search(r'[0-9]', s):
        runs = re.findall(r'(?<![0-9.,:/])[0-9]+(?![0-9.,:/])', t)
        if runs and all(x in _NE_NUM_WORDS for x in runs) and not re.search(r'[०-९]', t):
            rej = re.sub(r'(?<![0-9.,:/])[0-9]+(?![0-9.,:/])', lambda m: _NE_NUM_WORDS[m.group(0)], t)
            if rej != t and not re.search(r'[0-9]', rej):
                out.append(('digits_ne_words', rej))
    return out


# ---------------------------------------------------------------------------
# [2026-12-19] 介護現場の誤訳傾向への重点強化（ユーザーの指示: 身体部位 / 体位・機器の動詞 / 口語・フィラー /
# 順序・数字カウント / 用品）。新しい対訳は作らず、学習データ（ユーザーのデータ）から:
#   (1) 該当する行を Phase 2 で重く学ぶ（倍率）
#   (2) 日本語の原文にフィラー（はい、じゃあ / 〜ね）や助詞1つの抜け（音声認識の崩れ）を入れた変種（訳はそのまま）
#   (3) 数字・カウント（1、2、3 / いち、に、さん）の決まった対訳
#   (4) CPO: 正しい訳の部位・動詞を、実際に起きた取り違え（お尻→背中、向く→見る、ベッドが動く→歩く など）に
#       差し替えたものを不正解側にする
# ---------------------------------------------------------------------------
CARE_FOCUS_DEFAULT = {
    'enabled': True, 'oversample': 3, 'max_extra_ratio': 0.15,
    'filler_variants': 300, 'asr_noise_variants': 300, 'count_rows': True, 'cpo_per_kind': 60,
    'ja_regex': r'お尻|おしり|臀部|腰|背中|肩|首|膝|ひざ|肘|ひじ|手足|足|ベッド.{0,8}(上が|下が|動|起こ|上げ|下げ)|'
                r'(右|左|横|こちら|向こう)を?向|当て物|パッド|おむつ|オムツ|冷たいですよ|温かいですよ|チクッ|今度は|次は|'
                r'もう一度|このまま|たまま|ナースコール|ポータブルトイレ|ベッド柵|フットレスト|防水シーツ|ズボン|布団|力を(入れ|抜)|'
                r'きれいに|綺麗に|きれいにな|綺麗にな|(襟|服|後ろ|前|裾)を?(直|整)|洗いま|拭きま|万歳|バンザイ|できますか|できました',
    'ne_regex': r'चाक|नितम्ब|कम्मर|पिठ्युँ|ढाड|काँध|घाँटी|घुँडा|कुहिना|खुट्टा|फर्क|कोल्टे|प्याड|डाइपर|यसपछि|सफा|मिलाउ|मिलाइ|सक्नुहुन्छ|सक्नुभयो|तयार भयो',
}
# (ja 原文の手がかり, 正しい訳語の正規表現, 取り違えた訳語) … ja->ne の訳文で差し替える
_CF_NE_SWAPS = [
    ('body_hip', r'お尻|おしり|臀部', r'नितम्ब|चाक', 'पिठ्युँ'),
    ('body_waist', r'腰', r'कम्मर', 'पिठ्युँ'),
    ('body_back', r'背中', r'पिठ्युँ|ढाड', 'कम्मर'),
    ('body_shoulder', r'肩', r'काँध', 'घाँटी'),
    ('body_neck', r'首', r'घाँटी', 'काँध'),
    ('body_knee', r'膝|ひざ', r'घुँडा', 'कुहिना'),
    ('body_elbow', r'肘|ひじ', r'कुहिना', 'घुँडा'),
    ('turn_vs_look', r'(右|左|横|こちら|向こう)を?向', r'फर्कनुहोस्|फर्किनुहोस्', 'हेर्नुहोस्'),
    ('bed_move_vs_walk', r'ベッド', r'उठ्दै|झर्दै|चल्दै', 'हिँड्दै'),
    ('next_vs_when_come', r'今度は|次は', r'यसपछि|अब', 'आउने बेला'),
    ('banzai_vs_market', r'万歳|バンザイ', r'दुवै हात (पूरा )?माथि', 'बाजार'),
    ('can_you_vs_can_i', r'できますか', r'सक्नुहुन्छ', 'सक्छु'),
    ('done_vs_did', r'できました', r'तयार भयो|सक्नुभयो', 'गर्नुभयो'),
    ('clean_vs_beautiful', r'きれい|綺麗', r'सफा', 'राम्री'),
    ('fix_clothes_vs_repair', r'直|整え', r'मिलाउँछु|मिलाउँछौं|मिलाउने|मिलाउनुहोस्|मिलाउँदै|मिलाइदिन्छु',
     {'मिलाउँछु': 'मर्मत गर्छु', 'मिलाउँछौं': 'मर्मत गर्छौं', 'मिलाउने': 'मर्मत गर्ने', 'मिलाउनुहोस्': 'मर्मत गर्नुहोस्',
      'मिलाउँदै': 'मर्मत गर्दै', 'मिलाइदिन्छु': 'मर्मत गरिदिन्छु'}),
]
# (ne 原文の手がかり, 正しい日本語訳の語, 取り違えた語) … ne->ja の訳文で差し替える
_CF_JA_SWAPS = [
    ('ja_body_hip', r'नितम्ब|चाक', r'お尻|臀部', '背中'),
    ('ja_body_waist', r'कम्मर', r'腰', '背中'),
    ('ja_body_back', r'पिठ्युँ|ढाड', r'背中', '腰'),
    ('ja_body_shoulder', r'काँध', r'肩', '首'),
    ('ja_body_knee', r'घुँडा', r'膝', '肘'),
    ('ja_turn_vs_look', r'फर्क|कोल्टे', r'向いて', '見て'),
]
_NE_DIGITS = str.maketrans('0123456789', '०१२३४५६७८९')
_JA_KANA_NUM = ['いち', 'に', 'さん', 'よん', 'ご', 'ろく', 'なな', 'はち', 'きゅう', 'じゅう']
_NE_WORD_NUM = ['एक', 'दुई', 'तीन', 'चार', 'पाँच', 'छ', 'सात', 'आठ', 'नौ', 'दस']


def _care_focus_cfg(prep: dict) -> dict:
    c = dict(CARE_FOCUS_DEFAULT)
    c.update(prep.get('care_focus') or {})
    return c


def _care_focus_match(r: dict, cf: dict) -> bool:
    import re
    if r.get('src_lang') == 'ja' and re.search(cf['ja_regex'], r.get('source', '')):
        return True
    if r.get('tgt_lang') == 'ja' and re.search(cf['ja_regex'], r.get('target', '')):
        return True
    if r.get('src_lang') == 'ne' and re.search(cf['ne_regex'], r.get('source', '')):
        return True
    return r.get('tgt_lang') == 'ne' and bool(re.search(cf['ne_regex'], r.get('target', '')))


def _ja_filler_variant(src: str, rng) -> str:
    """日本語の話し言葉らしくフィラーを入れる（意味は変えない）。"""
    import re
    opts = []
    opts.append('はい、じゃあ、' + src)
    if '、' in src:
        i = src.index('、')
        opts.append(src[:i] + 'ね' + src[i:])
    if re.search(r'ください。$', src):
        opts.append(re.sub(r'ください。$', 'くださいね。', src))
    if re.search(r'ます。$', src):
        opts.append(re.sub(r'ます。$', 'ますね。', src))
    return rng.choice(opts)


def _ja_asr_noise_variant(src: str, rng) -> str:
    """音声認識の軽い崩れ: 助詞（を・が・に・は・で）を1つ落とす。落とせなければ ''。"""
    import re
    pos = [m.start() for m in re.finditer(r'(?<=[\u4e00-\u9fff\u30a0-\u30ff])[をがにはで](?=[\u3040-\u30ff\u4e00-\u9fff])', src)]
    if not pos:
        return ''
    i = rng.choice(pos)
    return src[:i] + src[i + 1:]


def _care_count_rows() -> list:
    """数字・カウントの決まった対訳（リハビリ・体位保持の数え上げ。「に。」「さん。」の取り違え対策）。"""
    rows = []
    for start in range(1, 48, 3):
        for n in (3, 5):
            seq = list(range(start, start + n))
            if seq[-1] > 50:
                continue
            ja = '、'.join(str(x) for x in seq) + '。'
            ne = ', '.join(str(x) for x in seq).translate(_NE_DIGITS) + '।'
            rows.append({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': ja, 'target': ne, 'domain': 'care_focus_count'})
            rows.append({'src_lang': 'ne', 'tgt_lang': 'ja', 'source': ne, 'target': ja, 'domain': 'care_focus_count'})
    for a in range(0, 8):
        for n in (3,):
            idx = list(range(a, a + n))
            ja = '、'.join(_JA_KANA_NUM[i] for i in idx) + '。'
            ne = ', '.join(_NE_WORD_NUM[i] for i in idx) + '।'
            ja_d = '、'.join(str(i + 1) for i in idx) + '。'
            rows.append({'src_lang': 'ja', 'tgt_lang': 'ne', 'source': ja, 'target': ne, 'domain': 'care_focus_count'})
            rows.append({'src_lang': 'ne', 'tgt_lang': 'ja', 'source': ne, 'target': ja_d, 'domain': 'care_focus_count'})
    return rows


def _care_focus_conflict(r: dict) -> bool:
    """部位の訳が食い違う行（お尻 ↔ कम्मर＝腰 で、नितम्ब/चाक が無い）。お尻と腰を取り違える癖のもとになるので学習から外す。"""
    import re
    sl, tl, s, t = r.get('src_lang'), r.get('tgt_lang'), r.get('source', ''), r.get('target', '')
    ja, ne = (s, t) if (sl, tl) == ('ja', 'ne') else (t, s) if (sl, tl) == ('ne', 'ja') else ('', '')
    return bool(ja and re.search(r'お尻|おしり(?!ふき)|臀部', ja) and re.search(r'कम्मर', ne)
                and not re.search(r'नितम्ब|चाक', ne) and not re.search(r'腰', ja))


def _care_focus_extra_rows(pool: list, cf: dict, max_extra: int, seed=0):
    """Phase 2 に足す行（重点カテゴリの複製・フィラー/音声崩れの変種・数字カウント）と内訳を返す。"""
    import random
    rng = random.Random(seed)
    seen, focus = set(), []
    for r in pool:
        k = (r.get('src_lang'), r.get('tgt_lang'), r.get('source'))
        if k in seen or not r.get('target'):
            continue
        seen.add(k)
        if _care_focus_match(r, cf):
            focus.append(r)
    rng.shuffle(focus)
    extra, counts = [], {}
    for _ in range(max(0, int(cf.get('oversample', 3)) - 1)):
        extra += [dict(r) for r in focus]
    counts['focus_rows'] = len(focus)
    counts['focus_copies'] = len(extra)
    ja_src = [r for r in focus if r['src_lang'] == 'ja' and len(r['source']) >= 12 and r['source'].endswith(('。', '？', '！'))]
    rng.shuffle(ja_src)
    fil = []
    for r in ja_src[:int(cf.get('filler_variants', 300))]:
        v = _ja_filler_variant(r['source'], rng)
        if v and v != r['source'] and (r['src_lang'], r['tgt_lang'], v) not in seen:
            seen.add((r['src_lang'], r['tgt_lang'], v))
            fil.append(dict(r, source=v, domain='care_focus_filler'))
    rng.shuffle(ja_src)
    noi = []
    for r in ja_src[:int(cf.get('asr_noise_variants', 300))]:
        v = _ja_asr_noise_variant(r['source'], rng)
        if v and (r['src_lang'], r['tgt_lang'], v) not in seen:
            seen.add((r['src_lang'], r['tgt_lang'], v))
            noi.append(dict(r, source=v, domain='care_focus_asr_noise'))
    cnt = [r for r in (_care_count_rows() if cf.get('count_rows', True) else [])
           if (r['src_lang'], r['tgt_lang'], r['source']) not in seen]
    counts.update({'filler': len(fil), 'asr_noise': len(noi), 'count': len(cnt)})
    new = fil + noi + cnt
    extra = extra[:max(0, max_extra - len(new))] + new
    counts['total'] = len(extra)
    return extra, counts


def _care_focus_cpo_pairs(rows: list, max_per_kind: int, seed=0, exclude_keys=None):
    """正しい訳の部位・動詞を、実際に起きた取り違えに差し替えたものを不正解側にする（学習データのみ）。"""
    import random, re
    rng = random.Random(seed)
    pool = list(rows)
    rng.shuffle(pool)
    exclude_keys = exclude_keys or set()
    out, counts, seen = [], {}, set()
    for r in pool:
        k = (r.get('src_lang'), r.get('tgt_lang'), r.get('source'))
        t = r.get('target') or ''
        if k in seen or k in exclude_keys or not t:
            continue
        swaps = _CF_NE_SWAPS if (r['src_lang'] == 'ja' and r['tgt_lang'] == 'ne') else \
            _CF_JA_SWAPS if (r['src_lang'] == 'ne' and r['tgt_lang'] == 'ja') else []
        for kind, src_re, good_re, bad in swaps:
            if counts.get(kind, 0) >= max_per_kind:
                continue
            if not re.search(src_re, r['source']) or not re.search(good_re, t):
                continue
            rej = re.sub(good_re, bad if isinstance(bad, str) else (lambda m, _b=bad: _b.get(m.group(0), '')), t, count=1)
            if rej == t:
                continue
            counts[kind] = counts.get(kind, 0) + 1
            seen.add(k)
            out.append({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'],
                        'chosen': t, 'rejected': rej, 'glossary': [], 'domain': f'carefocus_{kind}'})
            break
    return out, counts


def _faithfulness_oversample_rows(rows, factor: int, max_extra: int, seed=0):
    """禁止（ja->ne/vi の禁止文）と数字（原文に算用数字）の行を factor 倍にするための複製分を返す。"""
    import random, re
    if factor <= 1 or max_extra <= 0:
        return []
    picked = [r for r in rows
              if re.search(r'[0-9]', r.get('source', ''))
              or (r.get('src_lang') == 'ne' and r.get('tgt_lang') == 'ja' and _ne_numword_missing(r.get('source', ''), ''))
              or (r.get('src_lang') == 'ja' and r.get('tgt_lang') in ('ne', 'vi') and re.search(_JA_PROHIBIT_RE, r.get('source', '')))
              or _is_prohibition_or_number_row(r)]  # [Drive 12-19 準拠] ネパール語数詞・साढे/लाख・各言語の禁止表現も対象
    extra = [dict(r) for r in picked for _ in range(factor - 1)]
    random.Random(seed).shuffle(extra)
    return extra[:max_extra]


def _synth_rejected_fails_gate(row: dict, rej: str, inv_rules) -> bool:
    import re
    sl, tl, src = row['src_lang'], row['tgt_lang'], row['source']
    if any(_rule_matches(ir, sl, tl, src, rej) for ir in inv_rules):
        return True
    return bool(re.search(r'[0-9]', src) and not re.search(r'[0-9०-९]', rej) and not _single_digit_words_ok(src, tl, rej))


def _build_synthetic_cpo_pairs(rows, inv_rules, max_per_kind: int, seed: int, exclude_keys=None):
    """学習データ（リーク除外済み）から対照ペアを種類ごとに最大 max_per_kind 件作る。"""
    import random
    rng = random.Random(seed)
    pool = list(rows)
    rng.shuffle(pool)
    exclude_keys = exclude_keys or set()
    out, counts, seen = [], {}, set()
    for r in pool:
        key = (r.get('src_lang'), r.get('tgt_lang'), r.get('source'))
        if key in seen or key in exclude_keys or not r.get('target'):
            continue
        res = _synth_contrast_pair(r, inv_rules)
        # [2026-12-19] 追加の型は「いまのゲートでも不合格になる誤り」のときだけ使う。Drive 12-19 夜のルール変更で
        # न〜नुहोस्（禁止の命令形）と 1〜9 の数詞（दुई जना など）は正しい訳として認められたので、それらは不正解側にしない
        cands = ([res] if res else []) + [(k, x) for k, x in _synth_contrast_pairs_extra(r)
                                          if _synth_rejected_fails_gate(r, x, inv_rules)]
        used = False
        for kind, rej in cands:
            if counts.get(kind, 0) >= max_per_kind:
                continue
            counts[kind] = counts.get(kind, 0) + 1
            used = True
            out.append({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'],
                        'chosen': r['target'], 'rejected': rej, 'glossary': [], 'domain': f'synth_{kind}'})
        if used:
            seen.add(key)
    return out, counts


def _app_prompt(sl: str, tl: str, text: str, glossary=(), turns=()) -> str:
    """アプリが送る形（PlamoPrompt.java の build と同じ文字列）。turns = 前の会話 [(原文, 訳), ...]（古い順）。"""
    T, M, K, V = '<|plamo:tag|>', '<|plamo:msg|>', '<|plamo:key|>', '<|plamo:val|>'
    p = f'{T}dataset{M}translation'
    for a, b in turns:
        p += f'{T}input{K}lang{V}{sl}{M}{a}{T}output{K}lang{V}{tl}{M}{b}'
    if glossary:
        p += f'{T}glossary' + ''.join(f'<|plamo:index|>{g[0]}<|plamo:item|>{g[1]}' for g in glossary)
    p += f'{T}input{K}lang{V}{sl}{M}{text}{T}output{K}lang{V}{tl}'
    return p + (f'{K}form{V}polite' if tl == 'ja' else '') + M


def _build_pfml3_prefix(row: dict, drop_glossary: bool = False) -> str:
    """訳させるプロンプト。row = source・tgt_lang（app の形では src_lang も）・glossary・history（app の形だけ。前の会話）。"""
    glossary = [] if drop_glossary else [g for g in (row.get('glossary') or []) if len(g) >= 2]
    if _PROMPT['form'] == 'app':
        sl = row.get('src_lang') or row['sl']
        # アプリは ne->ja の原文の数詞を必ず数字にしてから渡すので、学習でも同じ文を見せる（判定の原文は変換済みで、2 度通しても変わらない）
        pre = _ne_numbers_to_digits if sl == 'ne' and _PROMPT['ne_numbers'] else (lambda t: t)
        return _app_prompt(sl, row['tgt_lang'], pre(row['source']), glossary, [(pre(a), b) for a, b in (row.get('history') or ())])
    parts = ['<|plamo:tag|>dataset<|plamo:msg|>translation']
    if glossary:
        g_txt = '\n'.join(f'{g[0]} => {g[1]}' for g in glossary)
        parts.append(f'<|plamo:tag|>glossary<|plamo:msg|>{g_txt}')
    parts.append(f"<|plamo:tag|>input<|plamo:msg|>{row['source']}")
    parts.append(f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{row['tgt_lang']}<|plamo:msg|>")
    return ''.join(parts)


def _make_tokenize_fn(tokenizer, max_seq_len: int):
    import hashlib
    stop_tok_ids = tokenizer('<|plamo:tag|>', add_special_tokens=False).input_ids
    def _tok(row, is_train=True, phase_parity: int = 0):
        # Flip glossary-dropout parity between Phase 1 (0) and Phase 2 (1) so every sentence is learned both with & without glossary
        drop_g = is_train and ((int(hashlib.md5(row['source'].encode('utf-8')).hexdigest()[:8], 16) % 2) == (phase_parity % 2))
        prefix = _build_pfml3_prefix(row, drop_glossary=drop_g)
        target = row['target'] + '<|plamo:tag|>'
        p_ids = tokenizer(prefix, add_special_tokens=True).input_ids
        t_ids = tokenizer(target, add_special_tokens=False).input_ids
        if len(p_ids) + len(t_ids) > max_seq_len and row.get('history'):  # 長すぎるときは履歴を外す（訳を途中で切らない）
            p_ids = tokenizer(_build_pfml3_prefix({**row, 'history': []}, drop_glossary=drop_g), add_special_tokens=True).input_ids
        if len(p_ids) + len(t_ids) > max_seq_len and stop_tok_ids:
            # Preserve stop token at sequence end so the model never learns to omit EOS
            keep_t = max(len(stop_tok_ids), max_seq_len - len(p_ids))
            if keep_t > len(stop_tok_ids):
                t_ids = t_ids[:keep_t - len(stop_tok_ids)] + stop_tok_ids
            else:
                p_ids = p_ids[:max(1, max_seq_len - len(stop_tok_ids))]
                t_ids = stop_tok_ids
        ids = (p_ids + t_ids)[:max_seq_len]
        labels = ([-100] * len(p_ids) + t_ids)[:max_seq_len]
        return {'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': labels}
    return _tok


def _make_pad_collator(tokenizer):
    import torch
    def _collate(features):
        pad_id = tokenizer.pad_token_id
        max_len = max(len(f['input_ids']) for f in features)
        max_len = ((max_len + 7) // 8) * 8
        input_ids, attn, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f['input_ids'])
            input_ids.append(f['input_ids'] + [pad_id] * pad_n)
            attn.append(f['attention_mask'] + [0] * pad_n)
            labels.append(f['labels'] + [-100] * pad_n)
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attn, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
        }
    return _collate


def _stage_adapter_from_drive(work_dir: str, out_dir: str, adapter_name: str, local_prefix: str = 'staged_', force_sync: bool = False):
    import os, shutil, time
    drive_p = os.path.join(work_dir, adapter_name)
    local_p = os.path.join(out_dir, f'{local_prefix}{adapter_name}')
    local_w = os.path.join(local_p, 'adapter_model.safetensors')
    drive_w = os.path.join(drive_p, 'adapter_model.safetensors')
    need_sync = force_sync or (not os.path.isfile(os.path.join(local_p, 'adapter_config.json')))
    if not need_sync and os.path.isfile(local_w) and os.path.isfile(drive_w):
        try:
            if (os.path.getsize(drive_w) != os.path.getsize(local_w)) or (os.path.getmtime(drive_w) > os.path.getmtime(local_w)):
                need_sync = True
        except OSError:
            need_sync = True
    if need_sync:
        for _ in range(5):
            for _d in (work_dir, drive_p):
                if os.path.exists(_d):
                    try:
                        os.listdir(_d)
                    except OSError:
                        pass
            if os.path.isfile(os.path.join(drive_p, 'adapter_config.json')):
                break
            time.sleep(2)
        assert os.path.isfile(os.path.join(drive_p, 'adapter_config.json')), (
            f'❌ adapter_config.json が見つかりません: {drive_p}'
        )
        if os.path.exists(local_p):
            shutil.rmtree(local_p)
        shutil.copytree(drive_p, local_p)
    return local_p


def _configure_runtime_resources(torch_mod):
    import os, shutil
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    has_cuda = torch_mod.cuda.is_available()
    gpu_name = torch_mod.cuda.get_device_name(0) if has_cuda else 'CPU'
    vram_gb = torch_mod.cuda.get_device_properties(0).total_memory / (1024 ** 3) if has_cuda else 0.0
    cc_major = torch_mod.cuda.get_device_capability(0)[0] if has_cuda else 0
    use_bf16 = has_cuda and (cc_major >= 8) and torch_mod.cuda.is_bf16_supported()

    # CPU全コア最大活用
    _ncpu = os.cpu_count() or 4
    cpu_workers = min(16, max(2, _ncpu))
    os.environ['TOKENIZERS_PARALLELISM'] = 'true'
    os.environ['RAYON_NUM_THREADS'] = str(_ncpu)
    os.environ['OMP_NUM_THREADS'] = str(max(1, _ncpu // 2))
    os.environ['MKL_NUM_THREADS'] = str(max(1, _ncpu // 2))

    # システムRAM・高速ローカルNVMe / RAMディスク(/dev/shm) 自動検出
    try:
        ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / (1024 ** 3)
    except Exception:
        ram_gb = 12.0
    shm_free_gb = 0.0
    if os.path.isdir('/dev/shm'):
        try:
            shm_free_gb = shutil.disk_usage('/dev/shm').free / (1024 ** 3)
        except Exception:
            shm_free_gb = 0.0

    # 16GB以上RAMならArrowデータセット完全メモリ常駐 (keep_in_memory=True)
    keep_in_memory = (ram_gb >= 16.0)

    # 高速キャッシュ領域: 大RAM+大/dev/shmならtmpfs RAMディスク、それ以外はローカルNVMe
    if ram_gb >= 64.0 and shm_free_gb >= 32.0:
        fast_cache_dir = '/dev/shm/magi_fast_cache'
    elif os.path.isdir('/content') and os.access('/content', os.W_OK):
        fast_cache_dir = '/content/magi_fast_cache'
    else:
        fast_cache_dir = '/tmp/magi_fast_cache'
    try:
        os.makedirs(fast_cache_dir, exist_ok=True)
        # [ColabMagi 2026-12-22] HF_HOME は /dev/shm に置かない。/dev/shm は実行不可（noexec）で、判定役 LLM が使う
        # 高速化部品（.so）を読み込めず「failed to map segment from shared object」で未測定になった（A100 ハイメモリで実測）
        _hf_base = fast_cache_dir
        if fast_cache_dir.startswith('/dev/shm'):
            _hf_base = '/content/magi_fast_cache' if os.path.isdir('/content') and os.access('/content', os.W_OK) else '/tmp/magi_fast_cache'
            os.makedirs(_hf_base, exist_ok=True)
        os.environ.setdefault('HF_HOME', os.path.join(_hf_base, 'hf_home'))
        os.environ.setdefault('HF_DATASETS_CACHE', os.path.join(fast_cache_dir, 'hf_datasets'))
        import importlib.util as _ilu
        if _ilu.find_spec('hf_transfer') is not None:
            os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
    except Exception:
        pass

    # GPU計算スループット最大化 (TF32 + cuDNN autotune + Flash/MemEff SDPA)
    if has_cuda:
        torch_mod.set_float32_matmul_precision('high')
        torch_mod.backends.cudnn.benchmark = True
        if use_bf16:
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            try:
                if hasattr(torch_mod.backends.cuda, 'enable_flash_sdp'):
                    torch_mod.backends.cuda.enable_flash_sdp(True)
                    torch_mod.backends.cuda.enable_mem_efficient_sdp(True)
            except Exception:
                pass

    # VRAM階層別バッチサイズ最大化 (実効BS=32完全固定 / 推論はOOM時自動半減フォールバック付き)
    if use_bf16:
        if vram_gb >= 70:
            train_bs, grad_accum, eval_bs, inf_bs = 32, 1, 128, 512   # A100 80GB（PLaMo 大語彙の cross_entropy OOM 防止: Drive v3 準拠）
        elif vram_gb >= 35:
            train_bs, grad_accum, eval_bs, inf_bs = 32, 1, 64, 256    # A100 40GB（eval_bs=64: Drive v3 準拠）
        elif vram_gb >= 20:
            train_bs, grad_accum, eval_bs, inf_bs = 16, 2, 48, 128    # L4 22.5GB（Drive v3 準拠）
        else:
            train_bs, grad_accum, eval_bs, inf_bs = 8, 4, 32, 48      # 小VRAM bf16
    else:
        if vram_gb >= 14:
            # T4 15GB fp32: [ColabMagi 2026-12-19] ユーザー指示「GPU のメモリは半分以上使う」→ 1 枚あたりのバッチを 4→8 に
            # （勾配累積 8→4 で実効 32 は同じ）。足りなければ学習側の OOM 退避でバッチ半減・累積倍増に自動で戻る
            # （2026-12-20）翻訳の推論バッチ 48→64。足りなければ推論側の自動半減で戻る
            train_bs, grad_accum, eval_bs, inf_bs = 8, 4, 32, 64
        else:
            train_bs, grad_accum, eval_bs, inf_bs = 2, 16, 8, 12      # 低VRAM fp32
    return {
        'has_cuda': has_cuda,
        'gpu_name': gpu_name,
        'vram_gb': vram_gb,
        'ram_gb': ram_gb,
        'shm_free_gb': shm_free_gb,
        'keep_in_memory': keep_in_memory,
        'fast_cache_dir': fast_cache_dir,
        'use_bf16': use_bf16,
        'cpu_workers': cpu_workers,
        'train_bs': train_bs,
        'grad_accum': grad_accum,
        'eval_bs': eval_bs,
        'inf_bs': inf_bs,
    }


def _translate_batched_safe(cur_model, tokenizer, prompts, stop_ids, init_bs: int, max_new_toks: int = 192,
                            pad_cache: dict = None, label: str = '', log_every: int = 0):
    # [ColabMagi 2026-12-20] 途中で例外（メモリ不足など）になっても、トークナイザーの padding_side を必ず元に戻す。
    # 戻さないと、例外を受けて先へ進む呼び出し元（学習前の誤訳採取など）で、以降の学習が左詰めのまま進んでしまう
    _pad0 = getattr(tokenizer, 'padding_side', 'right')
    try:
        memo = _TR_MEMO
        mk = memo.model_key(cur_model) if (memo is not None and prompts) else None
        if mk is None:
            return _translate_batched_safe_impl(cur_model, tokenizer, prompts, stop_ids, init_bs, max_new_toks, pad_cache, label, log_every)
        # [ColabMagi 2026-12-21] 訳の控え: 同じ重み・同じ原文の訳は前回の実行のものを使い、残りだけを小分けに訳して控えに足す。
        # Colab が訳している途中（学習前の誤訳採取・自己蒸留・改善ループ・判定）で切れても、次の実行は訳し終えた所から続く
        prompts = list(prompts)
        keys = [memo.key(mk, max_new_toks, stop_ids, p) for p in prompts]
        outs = [memo.get(k) for k in keys]
        miss = [i for i, o in enumerate(outs) if o is None]
        if len(miss) < len(prompts):
            print(f"⏯️ [{label or '訳'}] 控えにある訳 {len(prompts) - len(miss)}/{len(prompts)} 件を再利用", flush=True)
        if pad_cache is None:
            pad_cache = {'checked': False, 'zero_pad': False, 'use_cache': False}
        for c0 in range(0, len(miss), memo.chunk):
            ch = miss[c0:c0 + memo.chunk]
            res = list(_translate_batched_safe_impl(cur_model, tokenizer, [prompts[i] for i in ch], stop_ids, init_bs, max_new_toks,
                                                    pad_cache, label, log_every))
            for i, r in zip(ch, res):
                outs[i] = r
                memo.put(keys[i], r)
            memo.flush_if_due(label)
        return outs
    finally:
        tokenizer.padding_side = _pad0


_TR_MEMO = None  # run_stage が入れる（保管場所と直接やり取りできる環境 = Colab）。None なら控えを使わない
TR_MEMO_DIR = 'tr_memo'


class _TrMemo:
    """訳の控え（重み・原文・生成の設定ごと）。作業フォルダーの tr_memo/memo.jsonl に追記し、一定時間ごとに保管場所へ送る。
    訳は貪欲法（do_sample=False）なので、同じ重み・同じ原文なら同じ訳になる。重みが変われば鍵が変わり、古い控えは使われない。"""

    def __init__(self, work_dir: str, interval_s: float = 480.0, chunk: int = 256, push=None):
        import os, time
        self.path = os.path.join(work_dir, TR_MEMO_DIR, 'memo.jsonl')
        self.interval_s, self.chunk, self.push = float(interval_s), max(8, int(chunk)), push
        self.d, self.new, self.last, self._mk = {}, [], time.time(), (None, None)
        try:
            if os.path.isfile(self.path):
                import json
                with open(self.path, encoding='utf-8') as f:
                    for ln in f:
                        try:
                            k, v = json.loads(ln)
                            self.d[k] = v
                        except Exception:  # noqa: BLE001  書きかけの最後の行など
                            continue
                print(f'⏯️ [訳の控え] 前回までの訳 {len(self.d)} 件を読み込みました', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [訳の控え] 読み込めないので使いません: {type(e).__name__}: {str(e)[:120]}')
            self.d = {}

    def model_key(self, model):
        """いまの LoRA の重みの指紋。LoRA つきのモデルでなければ None（控えを使わない）。"""
        try:
            import hashlib
            from peft import get_peft_model_state_dict
            name = getattr(model, 'active_adapter', 'default')
            name = name if isinstance(name, str) else 'default'
            sd = get_peft_model_state_dict(model, adapter_name=name)
            if not sd:
                return None
            h = hashlib.sha1()
            for k in sorted(sd):
                t = sd[k].detach()
                h.update(k.encode('utf-8'))
                h.update(str((tuple(t.shape), str(t.dtype))).encode())
                h.update(t.float().cpu().numpy().tobytes())
            base_dt = str(getattr(model, 'dtype', ''))
            return f"{h.hexdigest()[:24]}|{base_dt}|{getattr(getattr(model, 'config', None), '_name_or_path', '')}"
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def key(mk: str, max_new_toks: int, stop_ids, prompt: str) -> str:
        import hashlib
        stops = ','.join(str(x) for x in sorted(stop_ids)) if isinstance(stop_ids, (list, tuple, set)) else str(stop_ids)
        return hashlib.sha1(f'{mk}|{int(max_new_toks)}|{stops}|{prompt}'.encode('utf-8')).hexdigest()

    def get(self, k: str):
        return self.d.get(k)

    def put(self, k: str, v) -> None:
        if isinstance(v, str) and k not in self.d:
            self.d[k] = v
            self.new.append(k)

    def flush(self) -> None:
        import json, os
        if not self.new:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, 'a', encoding='utf-8') as f:
                for k in self.new:
                    f.write(json.dumps([k, self.d[k]], ensure_ascii=False) + '\n')
            self.new = []
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [訳の控え] 書き込みを省略: {type(e).__name__}: {str(e)[:120]}')

    def flush_if_due(self, label: str = '') -> None:
        import time
        self.flush()
        if _FAST_SAVE is not None:
            try:
                _FAST_SAVE(TR_MEMO_DIR)
            except Exception:  # noqa: BLE001
                pass
        if self.push is None or time.time() - self.last < self.interval_s:
            return
        self.last = time.time()
        try:
            self.push(f'訳の控え（{label or "訳"}・{len(self.d)} 件）')
            print(f'💾 [訳の控え] {len(self.d)} 件を保管場所へ送りました。ここで切れても、次の実行は訳し終えた所から続きます', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [訳の控え] 送信を省略（処理は続けます）: {type(e).__name__}: {str(e)[:160]}', flush=True)


def _translate_batched_safe_impl(cur_model, tokenizer, prompts, stop_ids, init_bs: int, max_new_toks: int = 192,
                                 pad_cache: dict = None, label: str = '', log_every: int = 0):
    import collections, gc, re, time, torch
    has_cuda = torch.cuda.is_available()
    cur_model.eval()
    prev_pad_side = getattr(tokenizer, 'padding_side', 'right')
    tokenizer.padding_side = 'left'

    if pad_cache is None:
        pad_cache = {'checked': False, 'zero_pad': False, 'use_cache': False}

    if not pad_cache['checked'] and len(prompts) >= 4 and init_bs > 1:
        p_ord = sorted(range(min(len(prompts), 40)), key=lambda i: len(prompts[i]))
        probe = [p_ord[0], p_ord[len(p_ord) // 3], p_ord[(2 * len(p_ord)) // 3], p_ord[-1]]
        with torch.inference_mode():
            cur_model.config.use_cache = False
            s_outs = []
            for pi in probe:
                i1 = tokenizer(prompts[pi], return_tensors='pt').to(cur_model.device)
                o1 = cur_model.generate(
                    **i1, max_new_tokens=max_new_toks, do_sample=False, use_cache=False,
                    eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                )
                s_outs.append(re.split(r'<\|plamo:|\n', tokenizer.decode(o1[0][i1['input_ids'].shape[1]:], skip_special_tokens=True).strip())[0].strip())
            # Probe KV-cache (use_cache=True) equivalence for 3-6x faster autoregressive decoding
            kv_ok = False
            kv_fail_reason = ''
            try:
                cur_model.config.use_cache = True
                kv_outs = []
                for pi in probe:
                    i1 = tokenizer(prompts[pi], return_tensors='pt').to(cur_model.device)
                    o1 = cur_model.generate(
                        **i1, max_new_tokens=max_new_toks, do_sample=False, use_cache=True,
                        eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                    )
                    kv_outs.append(re.split(r'<\|plamo:|\n', tokenizer.decode(o1[0][i1['input_ids'].shape[1]:], skip_special_tokens=True).strip())[0].strip())
                kv_ok = (kv_outs == s_outs)
                # [ColabMagi 2026-12-21] bf16（L4/A100）では丸めの差で 1 文だけ語が入れ替わることがあり、それだけで KV-Cache を
                # 切ると一般文 8,048 問が 30 分→3 時間になった（実測）。半精度のときは 4 文中 3 文以上が一致すれば有効にする。
                # fp32 は今までどおり全一致が条件（KV-Cache の本当の不具合は全文がずれる）
                if not kv_ok:
                    try:
                        _half = _model_is_half(cur_model)
                    except Exception:
                        _half = False
                    _same = sum(int(_a == _b) for _a, _b in zip(s_outs, kv_outs))
                    if _half and _near_same_outputs(s_outs, kv_outs):
                        kv_ok = True
                        print(f"   ℹ️ [{label}] 半精度の丸め差（{len(s_outs) - _same}/{len(s_outs)} 文）→ KV-Cache は有効のまま使います")
                if not kv_ok:  # [Drive v3 準拠] 不一致の中身を出す（原因を追えるように）
                    for _idx, (_a, _b) in enumerate(zip(s_outs, kv_outs)):
                        if _a != _b:
                            kv_fail_reason = (f'出力不一致 {len(s_outs) - _same}/{len(s_outs)} 文・半精度={_half}'
                                              f'(probe#{_idx}): off="{_a[:40]}" vs kv="{_b[:40]}"')
                            break
            except Exception as _kv_e:
                kv_ok = False
                kv_fail_reason = f'{type(_kv_e).__name__}: {str(_kv_e)[:180]}'
            cur_model.config.use_cache = kv_ok
            ib = tokenizer([prompts[pi] for pi in probe], return_tensors='pt', padding=True).to(cur_model.device)
            ob = cur_model.generate(
                **ib, max_new_tokens=max_new_toks, do_sample=False, use_cache=kv_ok,
                eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
            )
            b_outs = [
                re.split(r'<\|plamo:|\n', tokenizer.decode(ob[bi][ib['input_ids'].shape[1]:], skip_special_tokens=True).strip())[0].strip()
                for bi in range(len(probe))
            ]
        pad_cache['checked'] = True
        pad_cache['use_cache'] = kv_ok
        pad_cache['kv_fail_reason'] = kv_fail_reason
        pad_cache['zero_pad'] = (s_outs != b_outs)
        # [ColabMagi 2026-12-21] 半精度（L4/A100）では、左パディングでも丸めの差で 1 文だけ語が入れ替わることがある。
        # それで「同じ長さの文だけを束ねる」方式に落ちると、訳の控えの 256 文ごとの束が 3 文ずつになり、一般文 8,048 問が
        # 1 時間に 2,000〜2,600 問になった（実測）。半精度のときは 4 文中 3 文以上が一致すれば左パディングのまま束ねる。
        # fp32 は今までどおり全一致が条件（左パディングの本当の不具合は全文がずれる）
        if pad_cache['zero_pad']:
            try:
                _half_p = _model_is_half(cur_model)
            except Exception:
                _half_p = False
            _same_p = sum(int(_a == _b) for _a, _b in zip(s_outs, b_outs))
            if _half_p and _near_same_outputs(s_outs, b_outs):
                pad_cache['zero_pad'] = False
                print(f"   ℹ️ [{label}] 半精度の丸め差（{len(s_outs) - _same_p}/{len(s_outs)} 文）→ 左パディングのまま束ねます")
        tag = f'[{label}] ' if label else ''
        kv_msg = 'KV-Cache有効' if kv_ok else f"KV-Cache無効(安全フォールバック: {pad_cache.get('kv_fail_reason') or 'unknown'})"
        if pad_cache['zero_pad']:
            print(f'   ⚠️ {tag}左パディング差分検知 → ゼロパディング・バッチ推論 (bs={init_bs}, {kv_msg})')
        else:
            print(f'   ✅ {tag}左パディング等価性OK → 高速バッチ推論 (bs={init_bs}, {kv_msg})')

    use_kv = bool(pad_cache.get('use_cache', False))
    cur_model.config.use_cache = use_kv

    outputs = [''] * len(prompts)
    if pad_cache['zero_pad']:
        lg = collections.defaultdict(list)
        for i, pr in enumerate(prompts):
            lg[len(tokenizer(pr, add_special_tokens=True).input_ids)].append(i)
        groups = [lg[k] for k in sorted(lg.keys())]
    else:
        groups = [sorted(range(len(prompts)), key=lambda i: len(prompts[i]))]

    cur_bs = init_bs
    done_cnt = 0
    total_cnt = len(prompts)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for grp in groups:
            idx = 0
            while idx < len(grp):
                bids = grp[idx:idx + cur_bs]
                bpr = [prompts[i] for i in bids]
                try:
                    inp = tokenizer(bpr, return_tensors='pt', padding=(len(bpr) > 1)).to(cur_model.device)
                    p_len = inp['input_ids'].shape[1]
                    out = cur_model.generate(
                        **inp, max_new_tokens=max_new_toks, do_sample=False, use_cache=use_kv,
                        eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                    )
                    for bi, oi in enumerate(bids):
                        gen = tokenizer.decode(out[bi][p_len:], skip_special_tokens=True).strip()
                        outputs[oi] = re.split(r'<\|plamo:|\n', gen)[0].strip()
                    idx += len(bids)
                    done_cnt += len(bids)
                    if log_every > 0 and (done_cnt % log_every < len(bids) or done_cnt >= total_cnt):
                        dt = max(1e-6, time.perf_counter() - t0)
                        print(f'   🚀 [{label}] {done_cnt}/{total_cnt} 完了 ({done_cnt/dt:.1f} 問/秒, bs={cur_bs})')
                except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_e:
                    if 'out of memory' not in str(oom_e).lower() or cur_bs <= 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    print(f'   ⚠️ [{label}] 推論OOM → batch_size半減: {cur_bs}')
                    gc.collect()
                    if has_cuda:
                        torch.cuda.empty_cache()
    tokenizer.padding_side = prev_pad_side
    return outputs


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    import math
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def _find_flores_file(work_dir: str, out_dir: str, name: str):
    """FLORES-200 のファイルを探す（作業フォルダ → その下 → 展開先 → 出力先 → /content）。Drive の FUSE が新しいファイルを
    見せないことがあるので、ディレクトリ一覧を取り直してから確かめる。見つからなければ (None, 探した場所)。"""
    import glob, os
    stem = name.split('.jsonl')[0]
    roots = [work_dir, DEFAULT_EXTRACT_DIR, out_dir, '/content', '/kaggle/input']
    searched = []
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        try:
            os.listdir(r)  # FUSE のキャッシュを更新
        except OSError:
            pass
        searched.append(r)
        p = os.path.join(r, name)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p, searched
    for r in searched:
        if r == '/kaggle/input' or r == '/content':
            pat = os.path.join(r, '**', name)
        else:
            pat = os.path.join(r, '**', stem + '*.jsonl*')
        hits = sorted(h for h in glob.glob(pat, recursive=True)
                      if os.path.isfile(h) and 'OLD_DELETE' not in h and os.path.getsize(h) > 0)
        if hits:
            return hits[0], searched
    return None, searched


def _ext_bench_direction(r: dict) -> str:
    """外部ベンチ1行の方向 'ja->ne'。実ファイル(FLORES/NTREX)は src_lang/tgt_lang 形式。"""
    d = r.get('direction') or r.get('dir') or ''
    if not d and r.get('src_lang') and r.get('tgt_lang'):
        d = f"{r['src_lang']}->{r['tgt_lang']}"
    return d


def _ext_bench_texts(r: dict):
    """外部ベンチ1行の (原文, 参照訳)。実ファイルの参照訳の列名は reference。"""
    src = r.get('source') or r.get('src') or r.get('input') or ''
    ref = r.get('reference') or r.get('target') or r.get('ref') or r.get('output') or ''
    return src, ref


def _load_flores_items(path: str, dirs, per_dir: int):
    """方向ごとに per_dir 件まで読む。列名の違い（direction/dir・src_lang+tgt_lang、source/src/input、target/ref/output）を吸収。"""
    import gzip, json
    by_dir = {d: [] for d in dirs}
    keys = set()
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            keys.update(r.keys())
            d = _ext_bench_direction(r)
            if d not in by_dir or len(by_dir[d]) >= per_dir:
                continue
            src, ref = _ext_bench_texts(r)
            if not src or not ref:
                continue
            sl, tl = d.split('->')
            by_dir[d].append({'sl': sl, 'tl': tl, 'src': src, 'ref': ref})
    items = [x for d in dirs for x in by_dir[d]]
    return items, {d: len(by_dir[d]) for d in dirs}, keys


def _omission_rate(preds, refs, dirs_of) -> dict:
    """訳の長さが正解の半分未満（空白を除いた文字数）の割合。全体と方向別。preds が無ければ overall=0。"""
    import collections
    if not preds:
        return {'overall': 0.0}
    tot, bad = collections.Counter(), collections.Counter()
    for h, r, d in zip(preds, refs, dirs_of):
        lr = len(re.sub(r'\s+', '', r or ''))
        if lr < 8:
            continue
        om = len(re.sub(r'\s+', '', h or '')) < 0.5 * lr
        for k in ('overall', d):
            tot[k] += 1
            bad[k] += int(om)
    return {k: round(bad[k] / tot[k], 4) for k in tot} or {'overall': 0.0}


def _merge_extra_general_bench(items: list, work_dir: str, out_dir: str, pipe: dict, dirs, per_dir: int) -> list:
    """一般文の物差し（FLORES devtest）に、追加の外部ベンチ（pipe.external_general_extra_files: FLORES dev・NTREX-128）を足す。
    同じ (方向, 原文) の重複と、学習データ（Phase 1/2・VAL）に原文が入っている問題は外す。"""
    import json, os, unicodedata
    extra = [f for f in (pipe.get('external_general_extra_files') or []) if f]
    if not extra:
        return items

    def _n(t):
        return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '')).strip()
    train = set()
    for fn in (pipe.get('train_phase1_jsonl'), pipe.get('train_phase2_jsonl'), pipe.get('val_jsonl_name')):
        for root in (out_dir, os.path.join(work_dir, 'build'), work_dir):
            pth = os.path.join(root, fn) if fn and root else ''
            if pth and os.path.isfile(pth):
                with open(pth, encoding='utf-8') as f:
                    for ln in f:
                        if ln.strip():
                            r = json.loads(ln)
                            train.add(_n(r.get('source')))
                break
    seen = {(x['sl'], x['tl'], _n(x['src'])) for x in items}
    out, added, dropped = list(items), {}, 0
    for fn in extra:
        pth, _ = _find_flores_file(work_dir, out_dir, fn)
        if not pth:
            print(f'⚠️ [一般文ベンチ] {fn} が見つからないので足しません')
            continue
        its, cnt, _ = _load_flores_items(pth, dirs, int(pipe.get('external_general_extra_per_dir', per_dir)))
        n = 0
        for x in its:
            k = (x['sl'], x['tl'], _n(x['src']))
            if k in seen or k[2] in train:
                dropped += 1
                continue
            seen.add(k)
            out.append(x)
            n += 1
        added[os.path.basename(pth)] = n
    print(f"🌍 [一般文ベンチ] FLORES devtest {len(items)} 問 ＋ 追加 {added}（重複・学習データと同じ原文で外した {dropped} 問）"
          f"＝ 計 {len(out)} 問（学習データ照合 {len(train)} 文）")
    return out


def _paired_bootstrap_chrf(sacrebleu, hyp_c, hyp_b, refs, n_boot: int = 1000, seed: int = 20261219):
    """[ColabMagi 2026-12-19] 同じ問題での chrF++ の差（候補−比較相手）を対応ありブートストラップで検定する（Koehn 2004）。
    文ごとの統計量を引き直してコーパス chrF++ を再計算する。判定には使わずレポートに載せるだけ。
    戻り値: delta / ci95 / p_two_sided（差が 0 をまたぐ割合×2）/ n / n_boot / method"""
    import random
    n = len(refs)
    if n == 0 or len(hyp_c) != n or len(hyp_b) != n:
        return None
    full = round(sacrebleu.corpus_chrf(hyp_c, [refs], word_order=2).score - sacrebleu.corpus_chrf(hyp_b, [refs], word_order=2).score, 3)
    rng = random.Random(seed)
    try:
        from sacrebleu.metrics import CHRF
        m = CHRF(word_order=2)
        st_c = m._extract_corpus_statistics(list(hyp_c), [list(refs)])
        st_b = m._extract_corpus_statistics(list(hyp_b), [list(refs)])
        width = len(st_c[0])

        def _corpus(st, idx):
            tot = [0] * width
            for i in idx:
                row = st[i]
                for j in range(width):
                    tot[j] += row[j]
            return m._compute_score_from_stats(tot).score
        method = 'corpus_chrf_resampled'
    except Exception:
        sc = [sacrebleu.sentence_chrf(h, [r], word_order=2).score for h, r in zip(hyp_c, refs)]
        sb = [sacrebleu.sentence_chrf(h, [r], word_order=2).score for h, r in zip(hyp_b, refs)]
        st_c, st_b = sc, sb

        def _corpus(st, idx):
            return sum(st[i] for i in idx) / max(1, len(idx))
        method = 'sentence_chrf_mean'
    deltas = []
    for _ in range(int(n_boot)):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(_corpus(st_c, idx) - _corpus(st_b, idx))
    deltas.sort()
    lo = deltas[int(0.025 * (len(deltas) - 1))]
    hi = deltas[int(0.975 * (len(deltas) - 1))]
    le0 = sum(1 for d in deltas if d <= 0) / len(deltas)
    ge0 = sum(1 for d in deltas if d >= 0) / len(deltas)
    return {'delta': full, 'ci95': [round(lo, 3), round(hi, 3)], 'p_two_sided': round(min(1.0, 2 * min(le0, ge0)), 4),
            'n': n, 'n_boot': int(n_boot), 'method': method}


def _bootstrap_by_dir(sacrebleu, keys, hyp_c, hyp_b, refs, dirs, n_boot: int = 1000, seed: int = 20261219):
    """全体と方向別に _paired_bootstrap_chrf をかける。keys[i] は 'sl->tl'。"""
    out = {'overall': _paired_bootstrap_chrf(sacrebleu, hyp_c, hyp_b, refs, n_boot, seed)}
    for d in dirs:
        ix = [i for i, k in enumerate(keys) if k == d]
        out[d] = _paired_bootstrap_chrf(sacrebleu, [hyp_c[i] for i in ix], [hyp_b[i] for i in ix],
                                        [refs[i] for i in ix], n_boot, seed) if ix else None
    return out


def _bootstrap_md(bs: dict, dirs) -> list:
    rows = ['| 方向 | 差分 | 95%信頼区間 | p値（両側） |', '|---|---:|---|---:|']
    for d in ['overall'] + list(dirs):
        b = (bs or {}).get(d)
        if b:
            rows.append(f"| {d} | {b['delta']:+.2f} | {b['ci95'][0]:+.2f} 〜 {b['ci95'][1]:+.2f} | {b['p_two_sided']} |")
    return rows


def _import_sacrebleu():
    """sacrebleu が無ければその場で入れる（Colab/Kaggle）。"""
    try:
        import sacrebleu
        return sacrebleu
    except ImportError:
        import subprocess, sys
        print('📦 sacrebleu が無いので導入します（FLORES-200 chrF++ 用）')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sacrebleu'])
        import importlib
        importlib.invalidate_caches()
        import sacrebleu
        return sacrebleu


def _adapter_sig(work_dir: str, adapter_name: str) -> str:
    """アダプターの重みファイルの指紋（同じ重みなら FLORES の結果を再利用するため）。"""
    import hashlib, os
    p = os.path.join(work_dir, adapter_name, 'adapter_model.safetensors')
    if not os.path.isfile(p):
        return 'nofile'
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]


def _flores_items_sig(items) -> str:
    """訳の使い回しの鍵に使う問題の指紋。プロンプトの形が今までと違うときは、それも混ぜる（別の形の訳を使い回さない）。"""
    import hashlib, json
    body = json.dumps(items, ensure_ascii=False, sort_keys=True)
    body = body if _PROMPT['form'] == 'train' else f"form={_PROMPT['form']}|{body}"
    return hashlib.sha256(body.encode('utf-8')).hexdigest()[:16]


def _read_json_safe(path: str) -> dict:
    import json, os
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json_safe(path: str, data: dict) -> None:
    import json, os
    try:
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except OSError as e:
        print(f'⚠️ キャッシュ保存に失敗（続行）: {e}')


def _mcnemar_exact_test(b: int, c: int):
    import math
    n = b + c
    if n == 0:
        return {'b_regressed': 0, 'c_improved': 0, 'net_gain': 0, 'chi2_cc': 0.0, 'p_exact': 1.0, 'sig': 'n.s.'}
    k = min(b, c)
    log_half = math.log(0.5)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_prob = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half
        tail += math.exp(log_prob)
    p_exact = min(1.0, 2.0 * tail)
    chi2_cc = ((abs(b - c) - 1.0) ** 2) / n if abs(b - c) >= 1 else 0.0
    if p_exact < 0.001:
        sig = 'p < 0.001 (***)'
    elif p_exact < 0.01:
        sig = 'p < 0.01 (**)'
    elif p_exact < 0.05:
        sig = 'p < 0.05 (*)'
    else:
        sig = 'n.s.'
    return {
        'b_regressed': b,
        'c_improved': c,
        'net_gain': c - b,
        'chi2_cc': round(chi2_cc, 4),
        'p_exact': round(p_exact, 6),
        'sig': sig,
    }


def check_environment(work_dir: str = DEFAULT_WORK_DIR, extract_dir: str = DEFAULT_EXTRACT_DIR):
    """セル1：環境・GPU・ベースライン比較対象・ZIP展開確認（ゼロベースReboot v1）。"""
    _install_plamo_kv_fix()
    import glob, os, shutil, subprocess, zipfile
    _prof = _PhaseProfiler('Cell1:EnvCheck')
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(extract_dir, exist_ok=True)

    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    for req_f in (pipe['eval_benchmark_file'], pipe['stat_eval_benchmark_file'], pipe['fix_bank_file']):
        p = os.path.join(work_dir, req_f)
        assert os.path.exists(p), f'❌ 必須ファイルが見つかりません: {p}'
    print('✅ 必須設定・評価ベンチマーク確認OK (159問 / 2,000問 / 補習バンク)')

    baseline_found = None
    for cand in ['adapter_production_current'] + list(pipe['baseline_adapter_candidates']):
        cp = os.path.join(work_dir, cand)
        if os.path.isfile(os.path.join(cp, 'adapter_config.json')):
            baseline_found = cand
            break
    print(f'✅ ゼロベース新規学習モード: ベースモデル={pipe["model_id"]} | 比較対象本番={baseline_found or "なし"}')
    _prof.mark('設定・比較対象確認')

    for zpath in sorted(glob.glob(f'{work_dir}/*.zip') + glob.glob('/content/*.zip')):
        try:
            with zipfile.ZipFile(zpath, 'r') as zf:
                zf.extractall(extract_dir)
            print('📦 ZIP展開OK:', os.path.basename(zpath))
        except zipfile.BadZipFile:
            print('⚠️ 不正ZIPスキップ:', os.path.basename(zpath))
    _prof.mark('ZIP展開')

    if not shutil.which('nvidia-smi'):
        raise RuntimeError('⚠️ GPUが割り当てられていません。ランタイムで L4 / A100 / T4 GPU を選択してください。')
    gpu_check = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,memory.total,compute_cap', '--format=csv,noheader'],
        capture_output=True, text=True,
    )
    if gpu_check.returncode == 0 and gpu_check.stdout.strip():
        print(f'✅ GPU確認OK: {gpu_check.stdout.strip()} | CPUコア数: {os.cpu_count()}')
    else:
        raise RuntimeError('❌ GPUが無効です。GPUランタイムで再実行してください。')
    _prof.mark('GPU確認')
    _prof.summary()
    return {'baseline': baseline_found, 'target_corpus_size': cfg['data_prep']['target_corpus_size']}


def prepare_reboot_v1_data(
    work_dir: str = DEFAULT_WORK_DIR,
    extract_dir: str = DEFAULT_EXTRACT_DIR,
    out_dir: str = DEFAULT_OUT_DIR,
    enable_opus_download: bool = True,
):
    """セル2：全ステージ最新優先統合 ＋ OPUS自然文拡充 ＝ 33,333件均等コーパス＆リーク0保証。"""
    _install_plamo_kv_fix()
    import collections, glob, hashlib, json, os, random, re, urllib.request, zipfile

    _prof = _PhaseProfiler('Cell2:DataPrep33333')
    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    prep = cfg['data_prep']

    NG_NE_STRICT = tuple(prep['ng_ne_strict'])
    PUNCT = tuple(prep['punct'])
    EXCLUDE_PREFIXES = tuple(prep['exclude_file_prefixes'])
    EXCLUDE_SUBSTRS = tuple(prep.get('exclude_file_substrings', []))
    TARGET_PER_DIR = prep['target_per_direction']
    TARGET_TOTAL = int(prep['target_corpus_size'])
    OPUS_F = prep['opus_filter']
    REJECT_JA = tuple(OPUS_F.get('reject_ja_patterns', []))
    REJECT_ENVI = tuple(w.lower() for w in OPUS_F.get('reject_en_vi_patterns', []))
    TIER1_JA = tuple(OPUS_F.get('tier1_domain_ja_keywords', []))
    TIER2_JA = tuple(OPUS_F.get('tier2_polite_ja_markers', []))
    MAX_OPUS_SCAN = int(OPUS_F.get('max_opus_scan_lines_per_source', 120000))
    GLOSS_BANK = {d: [list(p) for p in pairs] for d, pairs in prep.get('glossary_bank', {}).items()}
    # [ColabMagi 2026-12-18] ゲートと同じ基準で「数字落ち・禁止の反転」の訳を学習から外す（rules に無ければ既定で有効）
    FAITH_ON = bool((prep.get('faithfulness_filter') or {}).get('enabled', True))
    INV_RULES = cfg.get('audit_inversion_rules', [])
    faith_drops = collections.Counter()

    # 1) Load ALL 2,000 benchmark items as absolute zero-leak exclusion set (NFKC + whitespace normalized)
    import unicodedata as _ud

    def _norm_leak(txt: str) -> str:
        return re.sub(r'\s+', ' ', _ud.normalize('NFKC', txt)).strip()

    bench2000_path = os.path.join(work_dir, pipe['stat_eval_benchmark_file'])
    bench159_path = os.path.join(work_dir, pipe['eval_benchmark_file'])
    leak_block_set = set()
    if os.path.exists(bench2000_path):
        with open(bench2000_path, encoding='utf-8') as f:
            b2 = json.load(f)
        for it in b2['items']:
            leak_block_set.add((it['sl'], it['tl'], _norm_leak(it['src'])))
    if os.path.exists(bench159_path):
        with open(bench159_path, encoding='utf-8') as f:
            b1 = json.load(f)
        for sl, tl, s in b1['std_tests'] + b1['unseen_tests']:
            leak_block_set.add((sl, tl, _norm_leak(s)))
    for _cr in _care_ref_rows(work_dir):  # [Drive 12-19 夜 準拠] CareRef-200 の原文・正解訳も学習から隔離
        leak_block_set.add((_cr['sl'], _cr['tl'], _norm_leak(_cr['src'])))
        leak_block_set.add((_cr['tl'], _cr['sl'], _norm_leak(_cr['ref'])))
    for _gr in _glossary50_rows(work_dir, pipe) + _field_reg_rows(work_dir, pipe) + _weak_area_rows(work_dir, pipe) + _new_main_rows(work_dir):  # [Drive v4 準拠] Glossary-50・FieldReg-48 も学習から隔離
        leak_block_set.add((_gr['sl'], _gr['tl'], _norm_leak(_gr['src'])))
        leak_block_set.add((_gr['tl'], _gr['sl'], _norm_leak(_gr['ref'])))
    print(f'🛡️ ベンチマーク完全隔離キー数: {len(leak_block_set)} 件（NFKC+空白正規化・訓練混入 0件を強制）')
    _prof.mark('ベンチマーク隔離セット構築')

    def is_short_lexical(s: str, t: str) -> bool:
        return (len(s) <= 12 and not any(p in s for p in PUNCT)) or (len(t) <= 12 and not any(p in t for p in PUNCT))

    def passes_quality_gate(sl: str, tl: str, src: str, tgt: str, strict_opus: bool = False) -> bool:
        if (sl, tl) not in (('ja', 'ne'), ('ne', 'ja'), ('ja', 'vi'), ('vi', 'ja')):
            return False
        if not src or not tgt or '\ufffd' in src or '\ufffd' in tgt:
            return False
        if src == tgt:
            return False
        if len(tgt) > max(180, len(src) * 6):
            return False
        if strict_opus:
            if len(src) < OPUS_F['min_chars'] or len(src) > OPUS_F['max_chars']:
                return False
            if len(tgt) < OPUS_F['min_chars'] or len(tgt) > OPUS_F['max_chars']:
                return False
            ratio = len(tgt) / max(1, len(src))
            if ratio < OPUS_F['min_len_ratio'] or ratio > OPUS_F['max_len_ratio']:
                return False
            if re.search(r'https?://|www\.|<[a-zA-Z/]|@|\t|\r|\n', src + ' ' + tgt):
                return False
            if OPUS_F.get('require_digit_consistency', False):
                _deva_map = str.maketrans('०१२३४५६७८९', '0123456789')
                _sn = sorted(re.findall(r'\d+(?:[.,:/]\d+)?', src.translate(_deva_map)))
                _tn = sorted(re.findall(r'\d+(?:[.,:/]\d+)?', tgt.translate(_deva_map)))
                if _sn and _sn != _tn:
                    return False
        if tl == 'ne':
            if any(ng in tgt for ng in NG_NE_STRICT):
                return False
            if ('गाढा' in tgt and 'पातलो' in tgt and '薄い' not in src):
                return False
            if re.search(r'[ぁ-んァ-ヶ一-龥]', tgt):
                return False
            if not re.search(r'[\u0900-\u097F]', tgt):
                return False
            if strict_opus:
                ns = [c for c in tgt if not c.isspace()]
                deva = sum(1 for c in ns if '\u0900' <= c <= '\u097F')
                if deva / max(1, len(ns)) < OPUS_F['min_deva_ratio_ne']:
                    return False
        if tl == 'vi':
            if re.search(r'[\u0900-\u097Fぁ-んァ-ヶ一-龥]', tgt):
                return False
            if ('スタッフ' in src or '職員' in src) and ('Cụ' in tgt or 'cụ' in tgt) and ('nhân viên' not in tgt.lower()):
                return False
            if 'độ ấm cơ thể' in tgt.lower():
                return False
            if strict_opus and not re.search(r'[A-Za-zÀ-ỹ]', tgt):
                return False
        if tl == 'ja':
            if re.search(r'[\u0900-\u097F]', tgt):
                return False
            if 'ごしたい' in tgt:
                return False
            if strict_opus and not re.search(r'[ぁ-んァ-ヶ一-龥]', tgt):
                return False
        if sl == 'ja' and strict_opus and not re.search(r'[ぁ-んァ-ヶ一-龥]', src):
            return False
        if sl == 'ne' and strict_opus and not re.search(r'[\u0900-\u097F]', src):
            return False
        if FAITH_ON:
            _why = _faithfulness_issue(sl, tl, src, tgt, INV_RULES)
            if _why:
                faith_drops[_why] += 1
                return False
        return True

    def enrich_glossary(rec: dict) -> dict:
        if rec.get('glossary'):
            return rec
        d = f"{rec['src_lang']}->{rec['tgt_lang']}"
        pairs = GLOSS_BANK.get(d)
        if not pairs:
            return rec
        found = []
        s_txt, t_txt = rec['source'], rec['target']
        t_low = t_txt.lower()
        for gs, gt in pairs:
            if gs in s_txt and (gt in t_txt or gt.lower() in t_low):
                found.append([gs, gt])
                if len(found) >= 3:
                    break
        if found:
            rec['glossary'] = found
        return rec

    # 2) Build ordered file list (Latest-Wins: Stage 12 -> 11 -> 10 -> other Drive/ZIP Stage 1-9)
    ordered_paths = []
    seen_basenames = set()
    for fn in prep['priority_datasets_ordered']:
        p = os.path.join(work_dir, fn)
        if os.path.isfile(p):
            ordered_paths.append((p, fn))
            seen_basenames.add(fn)

    # [ColabMagi 2026-12-19] アクティブ蒸留の合格分（あれば）。Phase 2 の仕上げにも入れる
    _dist_p = os.path.join(work_dir, DISTILL_SFT_FILE)
    if os.path.isfile(_dist_p) and DISTILL_SFT_FILE not in seen_basenames:
        ordered_paths.append((_dist_p, DISTILL_SFT_FILE))
        seen_basenames.add(DISTILL_SFT_FILE)
        print(f'🧑‍🏫 アクティブ蒸留の対訳を学習に合流: {DISTILL_SFT_FILE}')

    # [ColabMagi 2026-12-19] Phase 2 に指定したファイルは、除外接頭辞（care_ など）に当たっても必ず読む。
    # 以前は care_user_fix_20261219.jsonl が 'care_' 除外に当たり、黙って 0 行になっていた
    for fn in list(prep.get('phase2_polish_files', [])) + list(prep.get('phase2_guaranteed_files', [])):
        if fn in seen_basenames:
            continue
        p = os.path.join(work_dir, fn)
        if os.path.isfile(p):
            ordered_paths.append((p, fn))
            seen_basenames.add(fn)
            print(f'📌 Phase 2 指定ファイルを学習に合流: {fn}')
        else:
            print(f'⚠️⚠️ Phase 2 指定ファイルが見つかりません: {fn}（この分は学習に入りません）')

    extra_candidates = sorted(glob.glob(f'{work_dir}/care_*.jsonl')) + sorted(
        glob.glob(f'{extract_dir}/**/care_*.jsonl', recursive=True)
    )
    for p in extra_candidates:
        bn = os.path.basename(p)
        if bn in seen_basenames or any(bn.startswith(pref) for pref in EXCLUDE_PREFIXES):
            continue
        if any(sub in bn for sub in EXCLUDE_SUBSTRS):
            continue
        ordered_paths.append((p, bn))
        seen_basenames.add(bn)

    domain_by_dir = collections.defaultdict(list)
    val_by_dir = collections.defaultdict(list)
    seen_train_keys = set()
    seen_val_keys = set()
    phase2_guaranteed = []
    phase2_core = []
    phase2_files_set = set(prep['phase2_polish_files'])
    if (cfg.get('distill') or {}).get('sft_in_phase2', True):
        phase2_files_set.add(DISTILL_SFT_FILE)
    phase2_guaranteed_set = set(prep.get('phase2_guaranteed_files', []))

    for p, bn in ordered_paths:
        is_p2 = bn in phase2_files_set
        is_p2_guar = bn in phase2_guaranteed_set
        _opener = gzip.open if p.endswith('.gz') else open
        with _opener(p, 'rt', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sl = (r.get('src_lang') or r.get('sl') or '').strip()
                tl = (r.get('tgt_lang') or r.get('tl') or '').strip()
                s = (r.get('src') or r.get('source') or '').strip()
                t = (r.get('tgt') or r.get('target') or '').strip()
                if FAITH_ON:
                    s, t = _norm_digits(s), _norm_digits(t)
                if not passes_quality_gate(sl, tl, s, t, strict_opus=False):
                    continue
                if is_short_lexical(s, t):
                    continue
                k_fwd = (sl, tl, s)
                if (sl, tl, _norm_leak(s)) in leak_block_set or (tl, sl, _norm_leak(t)) in leak_block_set:
                    continue
                rec = enrich_glossary({
                    'src_lang': sl, 'tgt_lang': tl, 'source': s, 'target': t,
                    'glossary': r.get('glossary', []), 'domain': r.get('domain', bn.replace('.jsonl', '')),
                })
                if _is_holdout_key(sl, tl, s):
                    if k_fwd not in seen_val_keys and k_fwd not in seen_train_keys:
                        seen_val_keys.add(k_fwd)
                        val_by_dir[f'{sl}->{tl}'].append(rec)
                elif _is_holdout_key(tl, sl, t):
                    continue
                else:
                    if k_fwd not in seen_train_keys and k_fwd not in seen_val_keys:
                        seen_train_keys.add(k_fwd)
                        domain_by_dir[f'{sl}->{tl}'].append(rec)
                        if is_p2_guar:
                            phase2_guaranteed.append(rec)
                        elif is_p2:
                            phase2_core.append(rec)

    dom_counts = {d: len(v) for d, v in domain_by_dir.items()}
    print(f'📚 Drive/ZIP 既存全ステージ統合（最新優先・自然文100%）: 合計 {sum(dom_counts.values())} 件 | 方向別={dom_counts}')
    _prof.mark('既存全ステージ統合・クレンジング')

    # 3) Build balanced isolated validation set
    val_rng = random.Random(prep['val_seed'])
    val_rows = []
    for d, cap in prep['val_dir_caps'].items():
        cand = list(val_by_dir.get(d, []))
        val_rng.shuffle(cand)
        val_rows.extend(cand[:cap])
    val_fwd = {(r['src_lang'], r['tgt_lang'], r['source']) for r in val_rows}
    val_rev = {(r['tgt_lang'], r['src_lang'], r['target']) for r in val_rows}

    # 3.1) Remove any reverse/cross-file VAL collisions from Step 2 domain pools BEFORE OPUS need calculation
    def _collides_val(r: dict) -> bool:
        kf = (r['src_lang'], r['tgt_lang'], r['source'])
        kr = (r['tgt_lang'], r['src_lang'], r['target'])
        return (kf in val_fwd) or (kf in val_rev) or (kr in val_fwd)

    val_scrubbed = 0
    for d_k in list(domain_by_dir.keys()):
        before_n = len(domain_by_dir[d_k])
        domain_by_dir[d_k] = [r for r in domain_by_dir[d_k] if not _collides_val(r)]
        val_scrubbed += before_n - len(domain_by_dir[d_k])
    phase2_guaranteed = [r for r in phase2_guaranteed if not _collides_val(r)]
    phase2_core = [r for r in phase2_core if not _collides_val(r)]
    if val_scrubbed:
        print(f'🛡️ VAL逆方向・異訳衝突を訓練プールから自動除外: {val_scrubbed} 件（リーク0保証）')

    # 3.5) Auto-harvest additional bidirectional glossary pairs from Drive domain corpus
    _g_seen = {d: {(a, b) for a, b in pairs} for d, pairs in GLOSS_BANK.items()}
    for d_k, rlist in domain_by_dir.items():
        for rec in rlist:
            for g in (rec.get('glossary') or []):
                if len(g) >= 2 and len(g[0]) >= 2 and len(g[1]) >= 2:
                    a, b = str(g[0]).strip(), str(g[1]).strip()
                    rev_d = f"{rec['tgt_lang']}->{rec['src_lang']}"
                    if (a, b) not in _g_seen.setdefault(d_k, set()):
                        _g_seen[d_k].add((a, b))
                        GLOSS_BANK.setdefault(d_k, []).append([a, b])
                    if (b, a) not in _g_seen.setdefault(rev_d, set()):
                        _g_seen[rev_d].add((b, a))
                        GLOSS_BANK.setdefault(rev_d, []).append([b, a])

    def _opus_register_tier(ja_txt: str, other_txt: str) -> int:
        # Returns 0 if rejected (news/politics/slang), 1=4-pillar domain match, 2=polite spoken, 3=general clean
        if any(bad in ja_txt for bad in REJECT_JA):
            return 0
        o_low = other_txt.lower()
        if any(bad in o_low for bad in REJECT_ENVI):
            return 0
        if any(kw in ja_txt for kw in TIER1_JA):
            return 1
        if any(mk in ja_txt for mk in TIER2_JA):
            return 2
        return 3

    def _reservoir_put(res_list: list, seen_cnt: int, cap: int, item: dict, r_rng):
        if cap <= 0:
            return
        if len(res_list) < cap:
            res_list.append(item)
        else:
            j = r_rng.randint(0, seen_cnt - 1)
            if j < cap:
                res_list[j] = item

    # 3.8) [ColabMagi 2026-12-22] 一般文の枠を、まず人の訳で埋める（会話集・SMOL・ALT）。残りを OPUS で埋める
    human_by_dir = collections.defaultdict(list)
    HG = prep.get('human_general') or {}
    _hg_read = 0
    for fn in (HG.get('files') or []) if HG.get('enabled') else []:
        p = os.path.join(work_dir, fn)
        if not os.path.isfile(p):
            print(f'⚠️ 人訳の一般文 {fn} が見つかりません（この分は OPUS で埋めます）')
            continue
        with open(p, encoding='utf-8') as f:
            for r in (json.loads(ln) for ln in f if ln.strip()):
                sl, tl, s, t = r['src_lang'], r['tgt_lang'], r['source'].strip(), r['target'].strip()
                if FAITH_ON:
                    s, t = _norm_digits(s), _norm_digits(t)
                kf = (sl, tl, s)
                is_first = fn in (HG.get('first') or [])  # first には 1 割の取り分け（holdout）を当てない。確認用の文と同じ行は、下の val の条件で外れる
                _hg_read += is_first
                if (not passes_quality_gate(sl, tl, s, t) or is_short_lexical(s, t) or _messy_target(tl, t) or kf in seen_train_keys
                        or (sl, tl, _norm_leak(s)) in leak_block_set or (tl, sl, _norm_leak(t)) in leak_block_set
                        or kf in val_fwd or kf in val_rev or (tl, sl, t) in val_fwd
                        or not is_first and (_is_holdout_key(sl, tl, s) or _is_holdout_key(tl, sl, t))):
                    continue
                seen_train_keys.add(kf)
                human_by_dir[f'{sl}->{tl}'].append(enrich_glossary({'src_lang': sl, 'tgt_lang': tl, 'source': s, 'target': t, 'glossary': [],
                                                                    'domain': 'human_' + fn.replace('.jsonl', '')}))
    _hg_rng = random.Random(prep['train_seed'] + 91)
    _hg_first = {'human_' + fn.replace('.jsonl', '') for fn in HG.get('first') or []}
    for d, rows in human_by_dir.items():
        _hg_rng.shuffle(rows)
        rows.sort(key=lambda r: r['domain'] not in _hg_first)  # 材料に無かった言葉を補う文は、枠があふれても必ず使う
        _hg_cap = int(float(HG.get('max_share', 0.6)) * max(0, TARGET_PER_DIR.get(d, 0) - len(domain_by_dir[d])))
        del rows[max(_hg_cap, sum(r['domain'] in _hg_first for r in rows)):]  # 枠が first の行より小さい方向（ne->ja）でも first は切らない
    if human_by_dir:
        print(f"🤝 一般文に人の訳を使用: { {d: len(v) for d, v in human_by_dir.items()} }")

    # 4) Expand each direction up to TARGET_PER_DIR (~8,333 each -> 33,333 total) using 4-pillar tiered OPUS reservoir sampling
    CLEAN_OPUS = bool(OPUS_F.get('clean_style'))  # 人の訳（ALT・TED）で書き方の整ったものだけ。日本語の字幕は普通の文に直す
    opus_by_dir = collections.defaultdict(list)
    opus_tier_stats = collections.Counter()
    if enable_opus_download:
        opus_cache_dir = os.path.join(out_dir, 'opus_cache')
        os.makedirs(opus_cache_dir, exist_ok=True)
        ua = 'Mozilla/5.0 (compatible; dataset-builder/1.0)'
        res_rng = random.Random(prep['train_seed'] + 77)
        for pair_key, src_list in prep.get('opus_sources', {}).items():
            l1, l2 = pair_key.split('-')  # l1='ja', l2='ne'|'vi'
            d12, d21 = f'{l1}->{l2}', f'{l2}->{l1}'
            need_12 = max(0, TARGET_PER_DIR.get(d12, 0) - len(domain_by_dir[d12]) - len(human_by_dir[d12]))
            need_21 = max(0, TARGET_PER_DIR.get(d21, 0) - len(domain_by_dir[d21]) - len(human_by_dir[d21]))
            if need_12 == 0 and need_21 == 0:
                continue
            tier_buckets = {
                d12: {1: [], 2: [], 3: []},
                d21: {1: [], 2: [], 3: []},
            }
            tier_seen = {
                d12: {1: 0, 2: 0, 3: 0},
                d21: {1: 0, 2: 0, 3: 0},
            }
            cap_map = {d12: need_12, d21: need_21}
            for src_info in src_list:
                if len(tier_buckets[d12][1]) >= need_12 and len(tier_buckets[d21][1]) >= need_21:
                    break
                if CLEAN_OPUS and not ('ALT' in src_info['name'] or 'TED2020' in src_info['name']):
                    continue
                z_local = os.path.join(opus_cache_dir, f"{src_info['name']}.zip")
                if os.path.isfile(z_local) and not zipfile.is_zipfile(z_local):
                    try:
                        os.remove(z_local)
                    except OSError:
                        pass
                if not os.path.isfile(z_local):
                    print(f"🌐 OPUS取得中: {src_info['name']} ({src_info['url']})")
                    z_part = z_local + '.part'
                    try:
                        req = urllib.request.Request(src_info['url'], headers={'User-Agent': ua})
                        with urllib.request.urlopen(req, timeout=120) as resp, open(z_part, 'wb') as out_f:
                            while True:
                                chunk = resp.read(1024 * 256)
                                if not chunk:
                                    break
                                out_f.write(chunk)
                        if not zipfile.is_zipfile(z_part):
                            raise zipfile.BadZipFile('downloaded file is not a valid zip')
                        os.replace(z_part, z_local)
                    except Exception as dl_e:
                        if os.path.exists(z_part):
                            try:
                                os.remove(z_part)
                            except OSError:
                                pass
                        print(f"⚠️ OPUS取得スキップ ({src_info['name']}): {dl_e}")
                        continue
                try:
                    with zipfile.ZipFile(z_local, 'r') as zf:
                        names = zf.namelist()
                        f1_name = next((n for n in names if n.endswith(f'.{l1}')), None)
                        f2_name = next((n for n in names if n.endswith(f'.{l2}')), None)
                        if not f1_name or not f2_name:
                            continue
                        scanned = 0
                        with zf.open(f1_name) as f1, zf.open(f2_name) as f2:
                            for raw1, raw2 in zip(f1, f2):
                                scanned += 1
                                if scanned > MAX_OPUS_SCAN:
                                    break
                                s1 = raw1.decode('utf-8', errors='ignore').strip()
                                s2 = raw2.decode('utf-8', errors='ignore').strip()
                                if FAITH_ON:
                                    s1, s2 = _norm_digits(s1), _norm_digits(s2)
                                if CLEAN_OPUS:
                                    s1, s2 = _subtitle_to_text(s1), re.sub(r'\s+(?=[।?!])', '', s2)
                                if not s1 or not s2:
                                    continue
                                tier = _opus_register_tier(s1, s2)
                                if tier == 0:
                                    continue
                                parity = int(hashlib.md5(f'{s1}|{s2}'.encode('utf-8')).hexdigest()[:8], 16) % 2
                                if parity == 0 and cap_map[d12] > 0:
                                    sl, tl, s, t, d = l1, l2, s1, s2, d12
                                elif parity == 1 and cap_map[d21] > 0:
                                    sl, tl, s, t, d = l2, l1, s2, s1, d21
                                elif cap_map[d12] > 0:
                                    sl, tl, s, t, d = l1, l2, s1, s2, d12
                                elif cap_map[d21] > 0:
                                    sl, tl, s, t, d = l2, l1, s2, s1, d21
                                else:
                                    break
                                if CLEAN_OPUS and (_messy_target(tl, t) or (tl == 'ja' and 'ALT' in src_info['name'])):
                                    continue  # ALT の日本語はニュースの「だ・である」なので、日本語への訳の手本にはしない
                                if not passes_quality_gate(sl, tl, s, t, strict_opus=True):
                                    continue
                                if is_short_lexical(s, t):
                                    continue
                                kf, kr = (sl, tl, s), (tl, sl, t)
                                if (sl, tl, _norm_leak(s)) in leak_block_set or (tl, sl, _norm_leak(t)) in leak_block_set:
                                    continue
                                if kf in val_fwd or kf in val_rev or kr in val_fwd:
                                    continue
                                if _is_holdout_key(sl, tl, s) or _is_holdout_key(tl, sl, t):
                                    continue
                                if kf in seen_train_keys:
                                    continue
                                seen_train_keys.add(kf)
                                rec = enrich_glossary({
                                    'src_lang': sl, 'tgt_lang': tl, 'source': s, 'target': t,
                                    'glossary': [], 'domain': f"opus_t{tier}_{src_info['name']}",
                                })
                                tier_seen[d][tier] += 1
                                _reservoir_put(tier_buckets[d][tier], tier_seen[d][tier], cap_map[d], rec, res_rng)
                except Exception as z_e:
                    print(f"⚠️ OPUS展開スキップ ({src_info['name']}): {z_e}")
                    if os.path.isfile(z_local) and not zipfile.is_zipfile(z_local):
                        try:
                            os.remove(z_local)
                        except OSError:
                            pass
            # Priority fill: Tier 1 (4-pillar domain) -> Tier 2 (polite spoken) -> Tier 3 (clean daily)
            for d in (d12, d21):
                rem = cap_map[d]
                for t_lvl in (1, 2, 3):
                    if rem <= 0:
                        break
                    take = tier_buckets[d][t_lvl][:rem]
                    opus_by_dir[d].extend(take)
                    opus_tier_stats[f'T{t_lvl}'] += len(take)
                    rem -= len(take)
        print(f'🎯 OPUS 4本柱リザーバ抽出内訳: {dict(opus_tier_stats)} (T1=介護/ユマニチュード/指導/上伊那関連, T2=丁寧会話, T3=一般自然文)')
        _prof.mark('OPUS 4本柱リザーバ拡充')

    # 5) Assemble final balanced Phase 1 (33,333 target) & 4-direction balanced Phase 2 (care polish + replay)
    rng = random.Random(prep['train_seed'])
    phase1_rows = []
    for d, cap in TARGET_PER_DIR.items():
        dom_list = list(domain_by_dir[d]) + human_by_dir[d]
        op_list = list(opus_by_dir[d])
        rng.shuffle(op_list)
        if len(dom_list) >= cap:
            first = [r for r in human_by_dir[d] if r['domain'] in _hg_first]
            selected = dom_list[:cap] + first[max(0, cap - len(domain_by_dir[d])):]  # 介護の行だけで枠が埋まる方向（ne->ja）でも、first は枠の外に足して全部使う
        else:
            selected = dom_list + op_list[:(cap - len(dom_list))]
        phase1_rows.extend(selected)
    if _hg_read:
        print(f"🤝 必ず使う行（first）: 読んだ {_hg_read} 行のうち {sum(r['domain'] in _hg_first for r in phase1_rows)} 行を Phase 1 に使用")
    rng.shuffle(phase1_rows)

    p2_guar_by_dir = collections.defaultdict(list)
    for r in phase2_guaranteed:
        p2_guar_by_dir[f"{r['src_lang']}->{r['tgt_lang']}"].append(r)
    p2_by_dir = collections.defaultdict(list)
    for r in phase2_core:
        p2_by_dir[f"{r['src_lang']}->{r['tgt_lang']}"].append(r)
    p2_cap = int(prep.get('phase2_max_per_direction', 900))
    p2_balanced_core = []
    for d in ('ja->ne', 'ne->ja', 'ja->vi', 'vi->ja'):
        g_rows = list(p2_guar_by_dir.get(d, []))
        d_rows = list(p2_by_dir.get(d, []))
        rng.shuffle(d_rows)
        rem_cap = max(0, p2_cap - len(g_rows))
        p2_balanced_core.extend(g_rows + d_rows[:rem_cap])
    p2_keys = {(r['src_lang'], r['tgt_lang'], r['source']) for r in p2_balanced_core}
    p2_replay_pool = [r for r in phase1_rows if (r['src_lang'], r['tgt_lang'], r['source']) not in p2_keys]
    rng.shuffle(p2_replay_pool)
    p2_replay_n = min(len(p2_replay_pool), int(len(p2_balanced_core) * float(prep.get('phase2_replay_ratio', 1.0))))
    phase2_rows = list(p2_balanced_core) + p2_replay_pool[:p2_replay_n]
    # [ColabMagi 2026-12-18] 仕上げ(Phase 2)で禁止・数字の行を重く学ぶ。致命エラー(禁止の反転)と数字落ちが不合格の大半のため。
    #   倍率 data_prep.phase2_faithfulness_oversample（既定 3＝元の1回＋複製2回）。複製は Phase 2 全体の 25% まで。
    _fo = int(prep.get('phase2_faithfulness_oversample', 3))
    p2_faith_extra = _faithfulness_oversample_rows(p2_balanced_core, _fo, max_extra=int(len(phase2_rows) * 0.25), seed=rng.random())
    if p2_faith_extra:
        phase2_rows += p2_faith_extra
        print(f'⚖️ Phase 2: 禁止・数字の行を {_fo} 倍に（複製 {len(p2_faith_extra)} 行を追加）')
    # [2026-12-19] 介護現場の誤訳傾向（部位・体位/機器の動詞・口語/フィラー・順序/数字カウント・用品）を重点強化
    _cf = _care_focus_cfg(prep)
    if _cf.get('enabled', True):
        _n1, _n2 = len(phase1_rows), len(phase2_rows)
        phase1_rows = [r for r in phase1_rows if not _care_focus_conflict(r)]
        phase2_rows = [r for r in phase2_rows if not _care_focus_conflict(r)]
        p2_balanced_core = [r for r in p2_balanced_core if not _care_focus_conflict(r)]
        print(f'🩺 部位の訳が食い違う行（お尻↔腰）を除外: Phase 1 {_n1 - len(phase1_rows)} / Phase 2 {_n2 - len(phase2_rows)} 行')
        _cf_extra, _cf_counts = _care_focus_extra_rows(list(p2_balanced_core) + list(phase1_rows), _cf,
                                                       max_extra=int(len(phase2_rows) * float(_cf.get('max_extra_ratio', 0.15))),
                                                       seed=rng.random())
        _cf_extra = [r for r in _cf_extra if (r['src_lang'], r['tgt_lang'], _norm_leak(r['source'])) not in leak_block_set]
        phase2_rows += _cf_extra
        print(f'🩺 Phase 2: 介護の重点強化（部位・体位/機器の動詞・口語・数字カウントなど）: {_cf_counts}')
    rng.shuffle(phase2_rows)

    # 6) Hard zero-leakage assertions against BOTH VAL_OUT and ALL 2,000 benchmark items
    # [Drive v4 準拠] 用語集つき対訳（glossary 付き）を Phase 1 に合流。用語集は Phase ごとに半分ずつ外して学ぶ（Glossary Dropout）。
    # ColabMagi 追加: VAL と衝突する行・ベンチの文と 9 割以上同じ型の行（判定の水増し防止）は入れない
    _glos_tr_fn = pipe.get('glossary_train_file', '')
    _glos_tr_p = os.path.join(work_dir, _glos_tr_fn) if _glos_tr_fn else ''
    if _glos_tr_p and os.path.isfile(_glos_tr_p):
        _bench_src = sorted({re.sub(r'\s+', '', k[2]) for k in leak_block_set})
        _g_add = _g_skip_leak = _g_skip_val = _g_skip_near = 0
        with open(_glos_tr_p, encoding='utf-8') as _gtf:
            for _ln in _gtf:
                if not _ln.strip():
                    continue
                _gr = json.loads(_ln)
                _sl, _tl = _gr.get('src_lang'), _gr.get('tgt_lang')
                _s, _t = (_gr.get('source') or '').strip(), (_gr.get('target') or '').strip()
                if not (_s and _t and _gr.get('glossary')):
                    continue
                _row = {'src_lang': _sl, 'tgt_lang': _tl, 'source': _s, 'target': _t, 'glossary': _gr['glossary'],
                        'domain': _gr.get('domain', 'v4_glossary')}
                if (_sl, _tl, _norm_leak(_s)) in leak_block_set or (_tl, _sl, _norm_leak(_t)) in leak_block_set:
                    _g_skip_leak += 1
                    continue
                if _collides_val(_row):
                    _g_skip_val += 1
                    continue
                if _near_dup_any(_norm_leak(_s), _bench_src, 0.9):
                    _g_skip_near += 1
                    continue
                phase1_rows.append(_row)
                _g_add += 1
        random.Random(20261219).shuffle(phase1_rows)
        print(f'📚 [v4 用語集層] {_glos_tr_fn} から {_g_add} 件を Phase 1 に合流（除外: ベンチ一致 {_g_skip_leak} / VAL 衝突 {_g_skip_val} '
              f'/ ベンチと 9 割以上同じ型 {_g_skip_near}）')
    elif _glos_tr_fn:
        print(f'⚠️⚠️ 用語集つき対訳 {_glos_tr_fn} が見つかりません（この分は学習に入りません）')

    for name_tag, rows in (('phase1', phase1_rows), ('phase2', phase2_rows)):
        l_val = sum(
            1 for r in rows
            if (r['src_lang'], r['tgt_lang'], r['source']) in val_fwd
            or (r['src_lang'], r['tgt_lang'], r['source']) in val_rev
            or (r['tgt_lang'], r['src_lang'], r['target']) in val_fwd
        )
        l_bench = sum(
            1 for r in rows
            if (r['src_lang'], r['tgt_lang'], _norm_leak(r['source'])) in leak_block_set
            or (r['tgt_lang'], r['src_lang'], _norm_leak(r['target'])) in leak_block_set
        )
        assert l_val == 0 and l_bench == 0, f'❌ リーク検知 ({name_tag}): val={l_val}, bench2000={l_bench}'

    min_c = prep['min_counts']
    assert len(val_rows) >= min_c['val_rows'], f'隔離検証データ不足: {len(val_rows)}件'
    if enable_opus_download:
        assert len(phase1_rows) >= min_c['phase1_train'], f'Phase1学習データ不足: {len(phase1_rows)}件'
        if len(phase1_rows) != TARGET_TOTAL:
            print(f'⚠️ Phase1件数が目標TARGET_TOTALと不一致: {len(phase1_rows)}件 vs 目標{TARGET_TOTAL}件 (差分 {len(phase1_rows) - TARGET_TOTAL:+d})')
    assert len(phase2_rows) >= min_c['phase2_train'], f'Phase2仕上げデータ不足: {len(phase2_rows)}件'

    p1_out = os.path.join(out_dir, pipe['train_phase1_jsonl'])
    p2_out = os.path.join(out_dir, pipe['train_phase2_jsonl'])
    val_out = os.path.join(out_dir, pipe['val_jsonl_name'])
    for out_p, rows in ((p1_out, phase1_rows), (p2_out, phase2_rows), (val_out, val_rows)):
        with open(out_p, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    p1_dir = dict(collections.Counter(f"{r['src_lang']}->{r['tgt_lang']}" for r in phase1_rows))
    p2_dir = dict(collections.Counter(f"{r['src_lang']}->{r['tgt_lang']}" for r in phase2_rows))
    val_dir = dict(collections.Counter(f"{r['src_lang']}->{r['tgt_lang']}" for r in val_rows))
    gloss_n = sum(1 for r in phase1_rows if r.get('glossary'))
    print(f'✅ Reboot v1 統合コーパス構築完了！ (目標={TARGET_TOTAL}件)')
    if FAITH_ON:
        print(f'🔢 忠実性フィルタ（ゲートと同じ基準: 数字落ち・禁止の反転）で除外: {dict(faith_drops)} | 全角数字は半角に統一')
    print(f'   - Phase 1（基盤統合）: {len(phase1_rows)} 件 | 方向別={p1_dir} | Glossary付与={gloss_n}件')
    print(f'   - Phase 2（介護仕上げ）: {len(phase2_rows)} 件 (均等コア{len(p2_balanced_core)}＋リプレイ{p2_replay_n}) | 方向別={p2_dir}')
    print(f'   - 隔離検証 (VAL): {len(val_rows)} 件 | 方向別={val_dir} | リーク検査=0 (VAL=0, 2000問=0)')
    _prof.mark('統合JSONL書出・リーク検証')
    _prof.summary()
    return {
        'phase1_count': len(phase1_rows),
        'phase2_count': len(phase2_rows),
        'faithfulness_drops': dict(faith_drops),
        'val_count': len(val_rows),
        'p1_by_dir': p1_dir,
    }



def _make_loraplus_trainer_cls(trainer_base, lr_ratio: float = 1.0):
    """LoRA+ (ICML 2024): assign higher LR (lr * lr_ratio) to lora_B matrices for faster, cleaner convergence with 100% GGUF compatibility."""
    if lr_ratio <= 1.0:
        return trainer_base

    class _LoRAPlusTrainer(trainer_base):
        def create_optimizer(self):
            if self.optimizer is not None:
                return self.optimizer
            import torch
            base_lr = float(self.args.learning_rate)
            wd = float(self.args.weight_decay)
            decay_a, nodecay_a, decay_b, nodecay_b = [], [], [], []
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                is_b = ('lora_B' in name) or ('lora_b' in name)
                is_nd = name.endswith('.bias') or ('norm' in name.lower())
                if is_b:
                    (nodecay_b if is_nd else decay_b).append(p)
                else:
                    (nodecay_a if is_nd else decay_a).append(p)
            if not (decay_b or nodecay_b):
                return super().create_optimizer()
            groups = []
            if decay_a:
                groups.append({'params': decay_a, 'lr': base_lr, 'weight_decay': wd})
            if nodecay_a:
                groups.append({'params': nodecay_a, 'lr': base_lr, 'weight_decay': 0.0})
            if decay_b:
                groups.append({'params': decay_b, 'lr': base_lr * lr_ratio, 'weight_decay': wd})
            if nodecay_b:
                groups.append({'params': nodecay_b, 'lr': base_lr * lr_ratio, 'weight_decay': 0.0})
            use_fused = (str(getattr(self.args, 'optim', '')).endswith('fused') and torch.cuda.is_available())
            kw = {'betas': (self.args.adam_beta1, self.args.adam_beta2), 'eps': self.args.adam_epsilon}
            if use_fused:
                kw['fused'] = True
            try:
                self.optimizer = torch.optim.AdamW(groups, **kw)
            except TypeError:
                kw.pop('fused', None)
                self.optimizer = torch.optim.AdamW(groups, **kw)
            return self.optimizer

    _LoRAPlusTrainer._magi_lr_ratio = float(lr_ratio)  # Kaggle の 2 GPU 学習（runner/ddp_train.py）で同じクラスを作り直すため
    return _LoRAPlusTrainer


def _average_top_lora_checkpoints(ckpt_root: str, log_history: list, top_k: int = 3):
    """Average top-K lowest eval_loss PEFT LoRA checkpoints on CPU (inverse-loss weighted). Returns (state_dict, used_steps) or (None, [])."""
    import glob, os, re, torch
    if top_k < 2 or not os.path.isdir(ckpt_root):
        return None, []
    step_loss = {}
    for entry in (log_history or []):
        if 'eval_loss' in entry and 'step' in entry:
            step_loss[int(entry['step'])] = float(entry['eval_loss'])
    cands = []
    for d in glob.glob(os.path.join(ckpt_root, 'checkpoint-*')):
        m = re.search(r'checkpoint-(\d+)$', d)
        if not m:
            continue
        st = int(m.group(1))
        sf = os.path.join(d, 'adapter_model.safetensors')
        bf = os.path.join(d, 'adapter_model.bin')
        wf = sf if os.path.isfile(sf) else (bf if os.path.isfile(bf) else None)
        if wf and st in step_loss:
            cands.append((step_loss[st], st, wf))
    if len(cands) < 2:
        return None, []
    cands.sort(key=lambda x: x[0])
    picked = cands[:top_k]
    inv_w = [1.0 / max(1e-4, loss) for loss, _, _ in picked]
    w_sum = sum(inv_w)
    norm_w = [w / w_sum for w in inv_w]

    avg_sd, orig_dtypes = {}, {}
    for w, (loss, st, wf) in zip(norm_w, picked):
        if wf.endswith('.safetensors'):
            from safetensors.torch import load_file
            sd = load_file(wf, device='cpu')
        else:
            sd = torch.load(wf, map_location='cpu')
        for k, v in sd.items():
            if k not in avg_sd:
                orig_dtypes[k] = v.dtype
                avg_sd[k] = v.float() * w
            else:
                avg_sd[k] = avg_sd[k] + v.float() * w
    for k in list(avg_sd.keys()):
        avg_sd[k] = avg_sd[k].to(orig_dtypes[k])
    return avg_sd, [(st, round(loss, 4)) for loss, st, _ in picked]



def _cpo_seq_avg_logprob(model, input_ids, attention_mask, prompt_lens):
    """長さ正規化された応答トークン平均対数確率を計算（プロンプト部はマスク）。"""
    import torch
    import torch.nn.functional as F
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    bsz, seq_len = targets.shape
    pos = torch.arange(seq_len, device=targets.device).unsqueeze(0).expand(bsz, seq_len)
    p_lens = torch.tensor(prompt_lens, device=targets.device).unsqueeze(1)
    # target index i corresponds to original token index i+1; response starts at prompt_len
    resp_mask = (pos >= (p_lens - 1)) & (attention_mask[:, 1:] > 0)
    denom = resp_mask.sum(dim=-1).clamp(min=1).float()
    return (tok_lp * resp_mask.float()).sum(dim=-1) / denom


def _load_cpo_pairs(work_dir: str, pipe: dict):
    """Phase 3 CPO 用選好ペア読込（不正行・chosen==rejected・ベンチ2000/159一致行をNFKC+空白正規化で除外）。"""
    import json, os, re, unicodedata as _ud

    def _norm(txt: str) -> str:
        return re.sub(r'\s+', ' ', _ud.normalize('NFKC', txt)).strip()

    info = {'file': pipe.get('cpo_pairs_file'), 'read': 0, 'used': 0, 'bad': 0, 'leak_excluded': 0}
    fn = pipe.get('cpo_pairs_file')
    if not fn:
        info['missing'] = True
        return [], info
    path = os.path.join(work_dir, fn)
    if not os.path.isfile(path):
        info['missing'] = True
        return [], info

    leak = set()
    b2p = os.path.join(work_dir, pipe['stat_eval_benchmark_file'])
    if os.path.isfile(b2p):
        with open(b2p, encoding='utf-8') as f:
            for it in json.load(f)['items']:
                leak.add((it['sl'], it['tl'], _norm(it['src'])))
    b1p = os.path.join(work_dir, pipe['eval_benchmark_file'])
    if os.path.isfile(b1p):
        with open(b1p, encoding='utf-8') as f:
            b1 = json.load(f)
        for sl, tl, s in b1['std_tests'] + b1['unseen_tests']:
            leak.add((sl, tl, _norm(s)))
    for _cr in _care_ref_rows(work_dir):  # [Drive 12-19 夜 準拠] CareRef-200 も CPO から隔離
        leak.add((_cr['sl'], _cr['tl'], _norm(_cr['src'])))
        leak.add((_cr['tl'], _cr['sl'], _norm(_cr['ref'])))
    import glob as _glob
    try:
        os.listdir(work_dir)  # [ColabMagi] Drive FUSE のキャッシュを更新してから探す
    except OSError:
        pass
    _ext_list = sorted(_glob.glob(os.path.join(work_dir, 'external_bench_*.jsonl.gz')))
    if not _ext_list:
        print('⚠️⚠️ [CPO] 外部ベンチ(external_bench_*.jsonl.gz)が見つかりません → FLORES 等との重複除外ができません。'
              'Colab ならランタイム再起動後に Cell 1 から')
    _n_ext = 0
    for _ext_gz in _ext_list:
        try:
            with gzip.open(_ext_gz, 'rt', encoding='utf-8') as _ef:
                for _eln in _ef:
                    if not _eln.strip():  # 空行で1ファイル丸ごと読込失敗にしない（Drive v3 準拠）
                        continue
                    _er = json.loads(_eln)
                    _ed = _ext_bench_direction(_er)  # [ColabMagi] src_lang/tgt_lang・reference 形式にも対応（以前は0件扱いだった）
                    if '->' in _ed:
                        _esl, _etl = _ed.split('->', 1)
                        _esrc, _etgt = _ext_bench_texts(_er)
                        _n_ext += 1
                        if _esrc:
                            leak.add((_esl, _etl, _norm(_esrc)))
                        if _etgt:
                            leak.add((_etl, _esl, _norm(_etgt)))
        except Exception as _ee:
            print(f'⚠️ [CPO] 外部ベンチ読込失敗 {os.path.basename(_ext_gz)}: {_ee}')
    info['ext_leak_rows'] = _n_ext
    if _ext_list:
        print(f'🛡️ [CPO] 外部ベンチ {len(_ext_list)} ファイル・{_n_ext} 行を重複除外の対象に追加')

    rows = []
    _cpo_paths = [path]
    _dcp = os.path.join(work_dir, DISTILL_CPO_FILE)
    if os.path.isfile(_dcp):  # [ColabMagi 2026-12-19] アクティブ蒸留の合格分（同じ除外を通す）
        _cpo_paths.append(_dcp)
        info['distill_file'] = DISTILL_CPO_FILE
    _ccp = os.path.join(work_dir, CLAUDE_CPO_FILE)
    if os.path.isfile(_ccp):  # [ColabMagi 2026-12-21] ログの誤訳から Claude が作ったペア（同じ除外を通す）
        _cpo_paths.append(_ccp)
        info['claude_file'] = CLAUDE_CPO_FILE
    _origin_counts = {}
    # [ColabMagi 2026-12-21] Claude 作成ファイルは自己蒸留ファイルより優先する: 同じ原文の自己蒸留ペアは Claude 側で置き換え、
    #   drop 印の付いた原文の自己蒸留ペアは使わない（正解側が誤っていた・差が無かったペアの監査結果）。ユーザーの CPO ファイルには触れない
    _cl_keys, _cl_drop = set(), set()
    if os.path.isfile(_ccp):
        with open(_ccp, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line) if line.strip() else None
                except json.JSONDecodeError:
                    r = None
                if isinstance(r, dict) and r.get('source'):
                    _k = (str(r.get('src_lang') or '').strip(), str(r.get('tgt_lang') or '').strip(), _norm(str(r['source'])))
                    (_cl_drop if r.get('drop') else _cl_keys).add(_k)
    info['claude_replaced'], info['claude_dropped'] = 0, 0
    for _cp in _cpo_paths:
        with open(_cp, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                info['read'] += 1
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    info['bad'] += 1
                    continue
                sl = (r.get('src_lang') or '').strip()
                tl = (r.get('tgt_lang') or '').strip()
                s = (r.get('source') or '').strip()
                ch = (r.get('chosen') or '').strip()
                rj = (r.get('rejected') or '').strip()
                if isinstance(r, dict) and r.get('drop'):
                    continue
                if _cp == _dcp and (sl, tl, _norm(s)) in _cl_drop:
                    info['claude_dropped'] += 1
                    continue
                if _cp == _dcp and (sl, tl, _norm(s)) in _cl_keys:
                    info['claude_replaced'] += 1
                    continue
                if (sl, tl) not in (('ja', 'ne'), ('ne', 'ja'), ('ja', 'vi'), ('vi', 'ja')) or not (s and ch and rj) or ch == rj:
                    info['bad'] += 1
                    continue
                if (sl, tl, _norm(s)) in leak or (tl, sl, _norm(ch)) in leak:
                    info['leak_excluded'] += 1
                    continue
                _row = {
                    'src_lang': sl, 'tgt_lang': tl, 'source': s, 'chosen': ch, 'rejected': rj,
                    'glossary': r.get('glossary') or [], 'domain': r.get('domain') or r.get('tag') or '',
                }
                # 出どころ（origin）を落とさない。落とすと「正解側がモデルや Claude の作った訳」のペアを数えられず、
                # 実対訳 1 : 作った訳 4 の上限（崩壊防止）が効かない（2026-12-21 まで常に「自己蒸留 0 件」と数えていた）
                _og = str(r.get('origin') or '').strip()
                if _og:
                    _row['origin'] = _og
                    if r.get('bt_chrf') is not None:
                        _row['bt_chrf'] = r.get('bt_chrf')
                    _origin_counts[_og] = _origin_counts.get(_og, 0) + 1
                if r.get('pool'):  # 候補集: 学習の直前に、いまのモデルが間違える文を選んで使う（_select_cpo_pool）
                    _row['pool'] = str(r['pool'])
                if isinstance(r.get('expect'), list):  # 正しい訳に必ず入る表現（正規表現のどれか）
                    _row['expect'] = [str(x) for x in r['expect']]
                rows.append(_row)
    info['used'] = len(rows)
    if _origin_counts:
        info['origins'] = _origin_counts
    return rows, info


def _select_cpo_pool(rows: list, pcfg: dict, seed: int):
    """[ColabMagi 2026-12-21] 候補集（pool の付いたペア）から、いまのモデルが間違えた文（on_policy=True）をすべて採り、
    間違えなかった文は同数（下限 min_easy）だけ採る。全体は max_total まで。候補集でないペアはそのまま。"""
    import random
    pool = [r for r in rows if r.get('pool')]
    if not pool:
        return rows, None
    rng = random.Random(seed)
    hard = [r for r in pool if r.get('on_policy')]
    easy = [r for r in pool if not r.get('on_policy')]
    rng.shuffle(hard)
    rng.shuffle(easy)
    max_total = int(pcfg.get('max_total', 600))
    # [ColabMagi 2026-12-21] 誤り文が上限を埋めると正しく訳せた文が 0 件になり（実測 hard 600 / easy 0）、
    # 60・70・80 分のように「できていた数」を忘れて退行した（Blind ne->ja -4）。上限の一定割合は正しく訳せた文に残す。
    reserve = min(len(easy), int(max_total * float(pcfg.get('easy_min_share', 0.4))))
    hard = hard[:max(0, max_total - reserve)]
    n_easy = max(int(pcfg.get('min_easy', 120)), int(len(hard) * float(pcfg.get('easy_per_hard', 1.0))))
    easy = easy[:max(0, min(n_easy, max_total - len(hard)))]
    keep = {id(r) for r in hard + easy}
    kinds = {}
    for r in hard:
        kinds[r['pool']] = kinds.get(r['pool'], 0) + 1
    return [r for r in rows if not r.get('pool') or id(r) in keep], {'pool': len(pool), 'hard': len(hard), 'easy': len(easy), 'hard_by_kind': kinds}


_SYNTHETIC_CHOSEN_ORIGINS = ('self_distill', 'claude_authored', 'claude_slot')  # 正解側が人手の対訳ではないペア（崩壊防止の上限の対象）


def _is_synthetic_chosen(row: dict) -> bool:
    return str(row.get('origin', '')).startswith(_SYNTHETIC_CHOSEN_ORIGINS)


_FAITH_DOMAIN_KEYS = ('prohib', 'num', 'digit', 'onpolicy', 't1_', 't3_')


def _is_faith_domain(domain: str) -> bool:
    d = (domain or '').lower()
    return any(k in d for k in _FAITH_DOMAIN_KEYS)


def _cpo_adoption(pre_acc, post_acc, h_pre, h_post, p2_loss, cpo_loss, max_val_inc, min_pref_acc,
                  require_improvement=True, pre_pn=None, post_pn=None, n_holdout=None, holdout_tol_pairs=0):
    """CPO を採るか。(採否, 見送り理由)。
    - eval_loss は悪化の上限（+max_val_inc）としてだけ使う
    - 取り置きの禁止・数字ペアがあれば、その選好正解率が下がったら採らない。require_improvement なら上がったときだけ採る
    - 取り置きが無いときは従来どおり（学習ペアの pref_acc か eval_loss のどちらかが改善）"""
    if cpo_loss > p2_loss + max_val_inc:
        return False, f'eval_loss 悪化が上限超え（+{cpo_loss - p2_loss:.4f} > +{max_val_inc}）'
    if post_acc < min_pref_acc:
        return False, f'pref_acc {post_acc:.1%} < 下限 {min_pref_acc:.0%}'
    if h_pre is not None and h_post is not None and h_post < h_pre - 1e-9:
        # [ColabMagi 2026-12-20 ユーザー選択] 取り置き n 組のうち holdout_tol_pairs 組までの低下は誤差として許す（1/160 組の差で落ちていた）
        _drop_pairs = (h_pre - h_post) * n_holdout if n_holdout else None
        if _drop_pairs is None or _drop_pairs > float(holdout_tol_pairs) + 1e-6:
            return False, f'禁止・数字の検証用正解率が低下（{h_pre:.1%}→{h_post:.1%}）'
    if pre_pn is not None and post_pn is not None:
        # [Drive 12-19 準拠] Dev159 の禁止/数字を実際に訳させた誤り数で決める（生成で数えるので最も直接的）
        if post_pn['prohib_errs'] > pre_pn['prohib_errs']:
            return False, f"Dev 禁止エラーが増えた（{pre_pn['prohib_errs']}→{post_pn['prohib_errs']}）"
        if post_pn['num_errs'] > pre_pn['num_errs']:
            return False, f"Dev 数字エラーが増えた（{pre_pn['num_errs']}→{post_pn['num_errs']}）"
        if post_pn['total_errs'] < pre_pn['total_errs']:
            return True, ''
        _other = (post_acc > pre_acc + 1e-9 or cpo_loss < p2_loss - 1e-6
                  or (h_pre is not None and h_post is not None and h_post > h_pre + 1e-9))
        if require_improvement and not _other:
            return False, 'Dev 禁止/数字エラーが同数で、他の指標も改善なし'
        return True, ''
    if h_pre is not None and h_post is not None:
        if require_improvement and not (h_post > h_pre + 1e-9 or cpo_loss < p2_loss - 1e-6):
            return False, '禁止・数字の検証用正解率も eval_loss も改善なし'
        return True, ''
    if require_improvement and not (post_acc > pre_acc + 1e-9 or cpo_loss < p2_loss - 1e-6):
        return False, '改善なし'
    return True, ''


_REP_LOOP_RES = (r'(.{4,40}?)\1{2,}', r'(\S{1,12})(?:\s+\1){3,}', r'(?<!\S)(\S{2,})(?:\s+\1){2,}(?!\S)')


def _has_repetition_loop(text: str) -> bool:
    """同じ句を3回以上続けて出す「ループ」（ゲートの repetition と同じ型。句は最大40字まで見る）。"""
    import re
    return any(re.search(p, text or '') for p in _REP_LOOP_RES)


_JA_INNER_SPACE = re.compile(r'[ぁ-んァ-ヶ一-龥ー、] [ぁ-んァ-ヶ一-龥]')


def _messy_target(tl: str, t: str) -> bool:
    """訳文が手本にならない書き方か（字幕の切れ端・粗いウェブの訳）。文末の印が無い、日本語の文字の間に空白、
    ネパール語にローマ字の単語や先頭の「-」、ベトナム語の小文字始まり。"""
    t = (t or '').strip()
    if tl == 'ja':
        return bool(_JA_INNER_SPACE.search(t)) or not re.search(r'[。！？!?」』）)…]$', t)
    if tl == 'ne':
        return not re.search(r'[।?!.”"\'’)»]$', t) or t.startswith(('-', '–')) or bool(re.search(r'[A-Za-z]{3,}', t))
    return not re.search(r'[.?!…”"\')»]$', t) or t[:1].islower()


def _subtitle_to_text(t: str) -> str:
    """日本語の字幕（句読点を使わず、空白で区切る）を普通の書き方に直す。文の途中で切れている行は空文字を返す。"""
    parts = re.split(r'(?<=[ぁ-んァ-ヶ一-龥々ー、。」』）)])[ \u3000]+(?=[ぁ-んァ-ヶ一-龥々「『（(])', (t or '').strip())
    out = parts[0]
    for p in parts[1:]:
        if re.search(r'(です|ます|でした|ました|ません|ください|でしょう|ましょう)$', out):
            out += '。'
        elif re.search(r'[はがてでとばらしも]$', out):
            out += '、'
        out += p
    if re.search(r'[。！？!?」』）)…]$', out):
        return out
    return out + '。' if re.search(r'(です|ます|ません|ください|[ただるいうくねよか])$', out) else ''


def _trusted_target(r: dict) -> bool:
    """[2026-12-22] 対照ペアの正解側にしてよい行か。OPUS は人の訳（ALT・TED）で書き方の整ったものだけ。
    字幕の訳（「。」が無く空白で区切る）を正解側にしたため、日本語の一般文の 2 割にその書き方が出ていた。介護などの行はそのまま使う。"""
    d = str(r.get('domain') or '')
    if not d.startswith('opus'):
        return True
    return ('ALT' in d or 'TED2020' in d) and not _messy_target(r.get('tgt_lang'), r.get('target'))


def _pair_sources(*paths) -> list:
    """対照ペアを作る元の学習データ（_trusted_target の行だけ）。"""
    import json
    out = []
    for p in paths:
        with open(p, encoding='utf-8') as f:
            out += [r for r in (json.loads(ln) for ln in f if ln.strip()) if _trusted_target(r)]
    return out


def _synth_repetition_pairs(rows, max_per_kind: int, seed: int, exclude_keys=None, min_chars: int = 30):
    """[2026-12-19] 長い文で同じ句を繰り返す癖・句点が抜ける癖を直すための対照ペア（学習データの正解訳から作る）。
    - repetition_loop: 正解訳の途中の句（8〜20字）を5回繰り返して途中で切った訳を不正解側にする
    - ja_period_dropped: 日本語訳の「。」を空白に崩した訳を不正解側にする"""
    import random
    rng = random.Random(seed)
    exclude_keys = exclude_keys or set()
    pool = [r for r in rows if r.get('target') and len(r['target']) >= min_chars
            and (r.get('src_lang'), r.get('tgt_lang'), r.get('source')) not in exclude_keys
            and not _has_repetition_loop(r['target'])]
    pool.sort(key=lambda r: -len(r['target']))  # 長い文を優先。文字数は言語で違うので、訳の言語ごとに同じ数まで取る
    pool = [r for tl in ('ja', 'ne', 'vi') for r in [x for x in pool if x['tgt_lang'] == tl][:max(1, max_per_kind * 4)]]
    rng.shuffle(pool)
    out, counts, seen = [], {}, set()
    for r in pool:
        key = (r['src_lang'], r['tgt_lang'], r['source'])
        if key in seen:
            continue
        t = r['target']
        cands = []
        if counts.get('repetition_loop', 0) < max_per_kind:
            n = len(t)
            a = rng.randint(n // 4, n // 2)
            span = t[a:a + rng.randint(8, 20)]
            if len(span.strip()) >= 6:
                rej = t[:a] + span * 5
                if _has_repetition_loop(rej):
                    cands.append(('repetition_loop', rej))
        if r['tgt_lang'] == 'ja' and '。' in t and counts.get('ja_period_dropped', 0) < max_per_kind:
            rej = t.replace('。', ' ').strip()
            if '、' in t and rng.random() < 0.5:  # 字幕の書き方: 読点も空白になる
                rej = rej.replace('、', ' ')
            if rej != t:
                cands.append(('ja_period_dropped', rej))
        # [ColabMagi 2026-12-22] 句をまるごと落とす癖（判定役 LLM で本番に負けた主因の一つ。日本語にする向きで多い）への対照ペア。
        # 読点で区切った句を 1 つ抜いた訳を不正解側にする。正解側は人手の正解訳のまま
        if counts.get('clause_dropped', 0) < max_per_kind:
            _rej_cd = _drop_one_clause(t, r['tgt_lang'], rng)
            if _rej_cd:
                cands.append(('clause_dropped', _rej_cd))
        if cands and any(k == 'clause_dropped' for k, _ in cands) and r['tgt_lang'] == 'ja' and rng.random() < 0.6:
            cands = [c for c in cands if c[0] == 'clause_dropped']  # 日本語訳では句落ちを優先（負けが多い向き）
        for kind, rej in ([rng.choice(cands)] if cands else []):  # 1文につき1種類
            counts[kind] = counts.get(kind, 0) + 1
            seen.add(key)
            out.append({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'],
                        'chosen': t, 'rejected': rej, 'glossary': [], 'domain': f'synth_{kind}'})
    return out, counts


def _drop_one_clause(t: str, tgt_lang: str, rng):
    """訳文から句を 1 つ抜いた文を返す（作れなければ None）。数字を含む句は抜かない（数字抜けは別の対照ペアが受け持つ）。"""
    sep = '、' if tgt_lang == 'ja' else ','
    parts = t.split(sep)
    if len(parts) < 2:
        return None
    idx = [i for i, c in enumerate(parts) if len(c.strip()) >= (4 if tgt_lang == 'ja' else 8) and not re.search(r'[0-9０-９०-९]', c)
           and i < len(parts) - 1]  # 文末の句（述語）は残す
    if not idx:
        return None
    i = rng.choice(idx)
    rej = sep.join(parts[:i] + parts[i + 1:]).strip()
    if tgt_lang != 'ja' and rej:
        rej = rej[0].upper() + rej[1:] if tgt_lang == 'vi' else rej
    return rej if rej and rej != t and len(rej) >= len(t) * 0.4 else None


def _build_repetition_onpolicy_pairs(model, tokenizer, rows, stop_ids, init_bs: int, max_sources: int = 600,
                                     seed: int = 0, exclude_keys=None, max_new_toks: int = 256):
    """[2026-12-19] 学習データの長い原文をいまのモデルで訳し、同じ句を繰り返した訳（ループ）や、
    日本語で「。」が抜けた訳を不正解側にする（オンポリシー）。FLORES・ベンチは使わない（学習データのみ）。"""
    import collections, random
    exclude_keys = exclude_keys or set()
    seen, cand = set(), []
    for r in sorted(rows, key=lambda x: -len(x.get('source') or '')):
        k = (r.get('src_lang'), r.get('tgt_lang'), r.get('source'))
        if not r.get('target') or k in seen or k in exclude_keys or _has_repetition_loop(r['target']):
            continue
        seen.add(k)
        cand.append(r)
        if len(cand) >= max_sources * 2:
            break
    random.Random(seed).shuffle(cand)
    cand = cand[:max_sources]
    info = {'sources': len(cand), 'failed': 0, 'kinds': {}}
    if not cand:
        return [], info
    prompts = [_build_pfml3_prefix({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source']}) for r in cand]
    gens = _translate_batched_safe(model, tokenizer, prompts, stop_ids, init_bs=init_bs,
                                   max_new_toks=max_new_toks, label='OnPolicy(繰り返し)')
    out, kinds = [], collections.Counter()
    for r, g in zip(cand, gens):
        g = (g or '').strip()
        if not g or g == r['target'].strip():
            continue
        why = ''
        if _has_repetition_loop(g):
            why = 'repetition_loop'
        elif r['tgt_lang'] == 'ja' and (('。' in r['target'] and '。' not in g and len(g) >= 25)
                                        or (_JA_INNER_SPACE.search(g) and not _JA_INNER_SPACE.search(r['target']))):
            why = 'ja_period_dropped'
        if not why:
            continue
        kinds[why] += 1
        out.append({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'],
                    'chosen': r['target'], 'rejected': g, 'glossary': [], 'domain': f'onpolicy_{why}'})
    info['failed'] = len(out)
    info['kinds'] = dict(kinds)
    return out, info


def _build_onpolicy_cpo_pairs(model, tokenizer, rows, cfg: dict, stop_ids, init_bs: int,
                              max_sources: int = 800, seed: int = 0, exclude_keys=None, max_new_toks: int = 192):
    """[ColabMagi 2026-12-18] モデル自身の誤訳を不正解側にした CPO ペアを作る（オンポリシーの不正解例）。
    学習データ（P2/P1・リーク除外済み）のうち禁止・数字・症状の規則に関わる原文をいまのモデルで訳し、
    ゲートと同じ基準で落ちた訳を rejected、学習データの正解訳を chosen にする。"""
    import collections, random, re
    inv_rules = cfg.get('audit_inversion_rules', [])
    sem_rules = [r for r in cfg.get('semantic_weakness_rules', []) if str(r.get('domain', '')).startswith(('t1_', 't3_'))]
    exclude_keys = exclude_keys or set()

    def _sem_issue(sl, tl, s, g):
        for r in sem_rules:
            if _rule_matches(r, sl, tl, s, g):
                return f"{r['domain']}"
        return ''

    def _relevant(r):
        sl, tl, s = r['src_lang'], r['tgt_lang'], r['source']
        if re.search(r'[0-9]', s):
            return True
        if sl == 'ja' and tl in ('ne', 'vi') and re.search(_JA_PROHIBIT_RE, s):
            return True
        if sl == 'ne' and tl == 'ja' and _ne_numword_missing(s, ''):
            return True
        if _is_prohibition_or_number_row({'source': s, 'target': ''}):
            return True
        for sr in sem_rules:
            if (sr.get('sl') and sr['sl'] != sl) or (sr.get('tl') and sr['tl'] != tl):
                continue
            if sr.get('src_any') and any(_src_word_hit(w, s, sr.get('src_word_boundary', False)) for w in sr['src_any']):
                return True
            if sr.get('src_regex') and re.search(sr['src_regex'], s):
                return True
        return False

    seen, cand = set(), []
    for r in rows:
        if not r.get('target'):
            continue
        k = (r['src_lang'], r['tgt_lang'], r['source'])
        if k in seen or k in exclude_keys or not _relevant(r):
            continue
        if _faithfulness_issue(r['src_lang'], r['tgt_lang'], r['source'], r['target'], inv_rules) or \
                _sem_issue(r['src_lang'], r['tgt_lang'], r['source'], r['target']):
            continue  # 正解訳そのものが規則に落ちる行は使わない
        seen.add(k)
        cand.append(r)
    random.Random(seed).shuffle(cand)
    cand = cand[:max_sources]
    info = {'sources': len(cand), 'failed': 0, 'kinds': {}}
    if not cand:
        return [], info
    prompts = [_build_pfml3_prefix({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source']})
               for r in cand]
    gens = _translate_batched_safe(model, tokenizer, prompts, stop_ids, init_bs=init_bs,
                                   max_new_toks=max_new_toks, label='OnPolicy')
    out, kinds = [], collections.Counter()
    for r, g in zip(cand, gens):
        g = (g or '').strip()
        if not g or g == r['target'].strip():
            continue
        why = _faithfulness_issue(r['src_lang'], r['tgt_lang'], r['source'], g, inv_rules) or \
            _sem_issue(r['src_lang'], r['tgt_lang'], r['source'], g)
        if not why:
            continue
        kinds[why] += 1
        out.append({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'],
                    'chosen': r['target'], 'rejected': g, 'glossary': [], 'domain': f'onpolicy_{why}'})
    info['failed'] = len(out)
    info['kinds'] = dict(kinds)
    return out, info


def _cpo_unlearned(idx: list, gaps: list, cpo_cfg: dict, seed: int) -> list:
    """学ばせる対の番号。hard_gap があれば、差（正しい訳 − 誤った訳 の 1 語あたりの対数確率）がそれより小さい = まだ見分けられていない対だけと、
    忘れないように残りの easy_share の割合。もう見分けられる対まで何周も学ばせると、正しい訳の丸暗記が進んで、ほかの文の訳が悪くなる（2026-12-22 の 8 回目）。"""
    import random
    hard = cpo_cfg.get('hard_gap')
    if hard is None:
        return list(idx)
    rng, easy = random.Random(seed + 13), float(cpo_cfg.get('easy_share', 0.0))
    return [i for i, g in zip(idx, gaps) if (rng.random() < easy) | (g < float(hard))]


def _cpo_keep_batches(tokenizer, rows: list, keep_cfg: dict, stop_ids: list, max_seq_len: int, seed: int) -> list:
    """「訳し方を変えたくない文」の束。[(文の番号の列, プロンプトの長さ), ...] の一覧で、長さの近いものどうし・並びは決まった順。"""
    import random
    enc = []
    for r in _opsd_pick_sources(rows, int(keep_cfg.get('rows', 600)), seed + 17):
        p = tokenizer(_build_pfml3_prefix(r, drop_glossary=True), add_special_tokens=True).input_ids
        y = tokenizer(r['target'].strip(), add_special_tokens=False).input_ids + stop_ids
        if len(p) + len(y) <= min(max_seq_len, int(keep_cfg.get('max_len', 256))):
            enc.append((p + y, len(p)))
    enc.sort(key=lambda e: len(e[0]))
    n = max(1, int(keep_cfg.get('batch', 4)))
    out = [enc[i:i + n] for i in range(0, len(enc), n)]
    random.Random(seed + 19).shuffle(out)
    return out


def _cpo_keep_kl(logits, t_idx, t_lp):
    """KL(学習前の自分 || いま)。上位 k 語と「その他」1 区分で測る。logits: [1, 語, 語彙] / t_idx, t_lp: [語, k]"""
    import torch
    s_lp = torch.log_softmax(logits[0].float(), dim=-1).gather(-1, t_idx)
    p = t_lp.exp()
    rest_t, rest_s = (1 - p.sum(-1)).clamp_min(1e-6), (1 - s_lp.exp().sum(-1)).clamp_min(1e-6)
    return ((p * (t_lp - s_lp)).sum(-1) + rest_t * (rest_t.log() - rest_s.log())).mean()


def _run_phase3_cpo(
    model,
    tokenizer,
    cpo_rows: list,
    cpo_cfg: dict,
    max_seq_len: int,
    eval_fn,
    post_p2_loss: float,
    use_bf16: bool,
    has_cuda: bool,
    prof=None,
    require_improvement: bool = True,
    faith_holdout_frac: float = None,
    cfg: dict = None,
    prohib_num_eval_items: list = None,
    ckpt=None,
    ckpt_tag: str = '',
    keep_rows: list = None,
):
    """Phase 3: Contrastive Preference Optimization (ALMA-R / CPO, Xu et al. ICML 2024).
    ckpt（_RoundCkpt）を渡すと、学習の最中も一定時間ごとに保存し、次の実行は同じ並び順の続きから学習する。
    参照モデル不要（VRAM増0）・長さ正規化・NLLアンカー付き・VAL損失安全ゲート付き。
    hard_gap（rules）= まだ見分けられていない対だけを学ばせる（_cpo_unlearned）。
    keep（rules）と keep_rows = 訳し方を変えたくない文。学習前の自分の確率（上位 top 語）に近いままにする（KL）。対の型だけを直し、ほかの文は動かさないため。
    """
    import copy, gc, math, random, time
    import torch
    import torch.nn.functional as F
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    if not cpo_cfg.get('enabled', True) or not cpo_rows:
        return post_p2_loss, 0.0, False

    t0 = time.time()
    epochs = int(cpo_cfg.get('num_train_epochs', 2))
    lr = float(cpo_cfg.get('learning_rate', 8e-6))
    wd = float(cpo_cfg.get('weight_decay', 0.01))
    warmup_ratio = float(cpo_cfg.get('warmup_ratio', 0.1))
    max_grad_norm = float(cpo_cfg.get('max_grad_norm', 1.0))
    beta = float(cpo_cfg.get('beta', 2.0))
    nll_w = float(cpo_cfg.get('nll_weight', 1.0))
    bs = max(1, int(cpo_cfg.get('batch_size', 4)))
    grad_accum = max(1, int(cpo_cfg.get('grad_accum', 4)))
    if torch.cuda.is_available():
        _cpo_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        _eff_bs = bs * grad_accum
        if use_bf16 and _cpo_vram >= 35 and _eff_bs >= 8:
            bs = min(_eff_bs, 16)          # A100 40/80GB
            grad_accum = max(1, _eff_bs // bs)
        elif use_bf16 and _cpo_vram >= 20 and _eff_bs >= 8:
            bs = min(_eff_bs, 8)           # L4 22.5GB
            grad_accum = max(1, _eff_bs // bs)
        elif not use_bf16:
            bs = min(bs, 2)                # T4 fp32 安全保護
            grad_accum = max(1, _eff_bs // bs)
    max_val_inc = float(cpo_cfg.get('max_val_loss_increase', 0.015))
    min_pref_acc = float(cpo_cfg.get('min_pref_acc', 0.70))
    seed = int(cpo_cfg.get('seed', 2026121603))

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    # SFT (_make_tokenize_fn) と完全統一: BOS付きプロンプト + '<|plamo:tag|>' 終端トークン
    stop_tok_ids = tokenizer('<|plamo:tag|>', add_special_tokens=False).input_ids or [eos_id]
    n_stop = len(stop_tok_ids)

    # Pre-tokenize all (prompt, chosen, rejected) triplets
    encoded = []
    is_faith = []
    for r in cpo_rows:
        prefix = _build_pfml3_prefix(r, drop_glossary=True)
        p_ids = tokenizer(prefix, add_special_tokens=True).input_ids
        c_ids = tokenizer(r['chosen'].strip(), add_special_tokens=False).input_ids + stop_tok_ids
        r_ids = tokenizer(r['rejected'].strip(), add_special_tokens=False).input_ids + stop_tok_ids
        if len(p_ids) >= max_seq_len - 4:
            continue
        if len(p_ids) + max(len(c_ids), len(r_ids)) > max_seq_len:
            keep_resp = max(n_stop + 1, max_seq_len - len(p_ids))
            c_ids = (c_ids[:keep_resp - n_stop] + stop_tok_ids) if len(c_ids) > keep_resp else c_ids
            r_ids = (r_ids[:keep_resp - n_stop] + stop_tok_ids) if len(r_ids) > keep_resp else r_ids
        encoded.append((p_ids + c_ids, p_ids + r_ids, len(p_ids)))
        is_faith.append(_is_faith_domain(r.get('domain', '')))

    if not encoded:
        return post_p2_loss, 0.0, False

    # [ColabMagi 2026-12-18] 忠実性（禁止・数字）の対照ペアの一部を学習に使わず取っておき、採否をその選好正解率で決める。
    # eval_loss は訳の滑らかさで、禁止・数字の正しさを測らないため（v2.2: CPO 後 eval_loss +0.0087 でも致命は減らず）。
    if faith_holdout_frac is None:
        faith_holdout_frac = float(cpo_cfg.get('faith_holdout_frac', 0.2))
    _f_idx = [i for i, f in enumerate(is_faith) if f]
    holdout = set()
    if faith_holdout_frac > 0 and len(_f_idx) >= 25:
        _hr = random.Random(seed + 7)
        _hr.shuffle(_f_idx)
        holdout = set(_f_idx[:max(5, min(300, int(len(_f_idx) * faith_holdout_frac)))])
    train_idx = [i for i in range(len(encoded)) if i not in holdout]
    hold_idx = sorted(holdout)

    def _collate_side(seqs):
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), ml), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
        return ids, mask

    device = next(model.parameters()).device

    def _pair_gaps(idx) -> list:
        """組ごとの差（正しい訳 − 誤った訳 の 1 語あたりの対数確率）。"""
        model.eval()
        sub, out = [encoded[i] for i in idx], []
        with torch.no_grad():
            for i in range(0, len(sub), bs):
                chunk = sub[i:i + bs]
                c_ids, c_mask = _collate_side([x[0] for x in chunk])
                r_ids, r_mask = _collate_side([x[1] for x in chunk])
                plens = [x[2] for x in chunk]
                c_ids, c_mask = c_ids.to(device), c_mask.to(device)
                r_ids, r_mask = r_ids.to(device), r_mask.to(device)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(has_cuda and use_bf16)):
                    c_lp = _cpo_seq_avg_logprob(model, c_ids, c_mask, plens)
                    r_lp = _cpo_seq_avg_logprob(model, r_ids, r_mask, plens)
                out += [float(x) for x in (c_lp.float() - r_lp.float()).cpu()]
        return out

    def _acc(gaps) -> float:
        return sum(g > 0 for g in gaps) / max(1, len(gaps))

    def _eval_pref_acc(idx) -> float:
        return _acc(_pair_gaps(idx))

    # [ColabMagi 2026-12-21] 再開: この回の学習が途中まで進んだ保存があり、ペアの中身も同じなら、その続きから学習する
    import hashlib as _hl_ck
    _enc_sig = _hl_ck.sha1(repr((len(encoded), sorted(holdout), [(len(a), len(b), c, a[-3:], b[-3:]) for a, b, c in encoded])).encode()).hexdigest()[:16]
    _part = ckpt.partial(ckpt_tag) if ckpt is not None else {}
    _pre_sd = ckpt.get_tensors(ckpt.PRE) if _part else None
    if _part and (_part.get('sig') != _enc_sig or _pre_sd is None or set(_pre_sd) != set(get_peft_model_state_dict(model))):
        # 途中の重みから「最初からやり直す」ことはできない（学習前の重みが要る）。学習前の重みがあればそこへ戻してやり直す
        print('ℹ️ [Phase3:CPO] 途中保存のペアがいまと違うので、この回は最初からやり直します')
        if _pre_sd is not None and set(_pre_sd) == set(get_peft_model_state_dict(model)):
            _cur_sd = get_peft_model_state_dict(model)
            set_peft_model_state_dict(model, {k: v.to(_cur_sd[k].dtype) for k, v in _pre_sd.items()})
        _part, _pre_sd = {}, None
    cpo_inf_bs = max(8, bs * 2) if (has_cuda and use_bf16) else max(2, bs)
    pre_pn = None
    if _part:
        pre_acc, h_pre, pre_pn = float(_part['pre_acc']), _part.get('h_pre'), _part.get('pre_pn')
        learn_idx = [int(i) for i in _part.get('learn') or train_idx]
        backup_sd = {k: v.clone() for k, v in _pre_sd.items()}
        print(f"⏯️ [Phase3:CPO] 学習の続きから再開: {int(_part['ep']) + 1}/{epochs} 周目の {int(_part['next'])}/{len(learn_idx)} 組目から"
              f"（学習前pref_acc={pre_acc:.1%}）", flush=True)
    else:
        _gaps = _pair_gaps(train_idx)
        pre_acc, learn_idx = _acc(_gaps), _cpo_unlearned(train_idx, _gaps, cpo_cfg, seed)
        h_pre = _eval_pref_acc(hold_idx) if hold_idx else None
        # [Drive 12-19 準拠] 学習前に Dev159 の禁止/数字の問題を実際に訳させて誤り数を数える
        if cfg is not None and prohib_num_eval_items:
            pre_pn = _score_prohib_and_num_errors(model, tokenizer, prohib_num_eval_items, cfg,
                                                  init_bs=cpo_inf_bs, max_new_toks=128)
            model.config.use_cache = False
            print(f"🛡️ [Phase3:CPO] 学習前 Dev 禁止/数字チェック ({pre_pn['n']}問): 禁止エラー={pre_pn['prohib_errs']} / 数字エラー={pre_pn['num_errs']}")
        backup_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        if ckpt is not None:
            ckpt.put_tensors(ckpt.PRE, backup_sd)  # この回の学習前の重み（不採用のとき・再開のときに戻す先）
    print(f'🎯 [Phase3:CPO] 開始: pairs={len(train_idx)}（うち学ばせる {len(learn_idx)} 組・忠実性の検証用に {len(hold_idx)} 組を取り置き）, ep={epochs}, lr={lr}, beta={beta}, nll_w={nll_w} | 学習前pref_acc={pre_acc:.1%}'
          + (f' | 検証用(禁止・数字) {h_pre:.1%}' if h_pre is not None else ''))

    if not learn_idx and epochs:
        print('ℹ️ [Phase3:CPO] まだ見分けられていない対がありません → この回は学習しません')
        return post_p2_loss, pre_acc, False

    # 訳し方を変えたくない文: 学習前の自分の確率（上位 top 語）を先に計算しておく
    keep_cfg = cpo_cfg.get('keep') or {}
    keep_w, keep_top = float(keep_cfg.get('weight', 1.0)), int(keep_cfg.get('top', 32))
    keep = _cpo_keep_batches(tokenizer, keep_rows, keep_cfg, stop_tok_ids, max_seq_len, seed) if (keep_rows and keep_cfg.get('enabled') and keep_w > 0) else []

    def _keep_logits(batch):
        ids, mask = _collate_side([x for x, _ in batch])
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(has_cuda and use_bf16)):
            lg = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        return torch.cat([lg[j, n - 1:len(x) - 1] for j, (x, n) in enumerate(batch)]).unsqueeze(0)  # 訳の位置だけ [1, 語, 語彙]

    keep_ref = []
    if keep:
        _now_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()} if _part else None
        if _part:
            set_peft_model_state_dict(model, backup_sd)  # 再開: 手本は「学習前の重み」のもの
        model.eval()
        with torch.no_grad():
            for b in keep:
                v, ix = torch.log_softmax(_keep_logits(b)[0].float(), dim=-1).topk(min(keep_top, len(tokenizer)), dim=-1)
                keep_ref.append((ix.cpu(), v.cpu()))
        if _part:
            set_peft_model_state_dict(model, _now_sd)
        print(f'⚓ [Phase3:CPO] 訳し方を変えたくない文 {sum(map(len, keep))} 件（学習前の上位 {keep_top} 語の確率に近いままにする・重み {keep_w}）')

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    total_steps = max(1, math.ceil(len(learn_idx) * epochs / (bs * grad_accum)))
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = random.Random(seed)
    model.train()
    optimizer.zero_grad()
    micro = 0
    _opt_steps = 0
    if _part:
        if _part.get('has_opt'):
            ckpt.restore_opt(optimizer)
        import warnings as _w_ck
        with _w_ck.catch_warnings():
            _w_ck.simplefilter('ignore')
            for _ in range(int(_part.get('opt_steps') or 0)):
                scheduler.step()  # 学習率の位置を合わせる
        micro, _opt_steps = int(_part.get('micro') or 0), int(_part.get('opt_steps') or 0)

    def _slice(ep_i, next_i, ep_loss_v, ep_n_v):
        if ckpt is not None and ckpt.tick(model, ckpt_tag, {
                'sig': _enc_sig, 'ep': ep_i, 'next': next_i, 'micro': micro, 'opt_steps': _opt_steps, 'ep_loss': ep_loss_v,
                'ep_n': ep_n_v, 'pre_acc': pre_acc, 'h_pre': h_pre, 'pre_pn': pre_pn, 'learn': learn_idx}, optimizer=optimizer):
            model.train()

    for ep in range(epochs):
        order = list(learn_idx)
        rng.shuffle(order)
        ep_loss = 0.0
        ep_n = 0
        _from = 0
        if _part:
            if ep < int(_part['ep']):
                continue  # 済みの周（並び順の乱数だけ進める）
            if ep == int(_part['ep']):
                _from, ep_loss, ep_n = int(_part['next']), float(_part.get('ep_loss') or 0.0), int(_part.get('ep_n') or 0)
        for start in range(_from, len(order), bs):
            chunk = [encoded[idx] for idx in order[start:start + bs]]
            c_ids, c_mask = _collate_side([x[0] for x in chunk])
            r_ids, r_mask = _collate_side([x[1] for x in chunk])
            plens = [x[2] for x in chunk]
            c_ids, c_mask = c_ids.to(device), c_mask.to(device)
            r_ids, r_mask = r_ids.to(device), r_mask.to(device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(has_cuda and use_bf16)):
                c_lp = _cpo_seq_avg_logprob(model, c_ids, c_mask, plens)
                r_lp = _cpo_seq_avg_logprob(model, r_ids, r_mask, plens)
                pref_loss = -F.logsigmoid(beta * (c_lp - r_lp)).mean()
                nll_loss = (-c_lp).mean()
                loss = (pref_loss + nll_w * nll_loss) / grad_accum
            loss.backward()
            if keep:  # 別に計算して足す（GPU メモリの山を低くする）
                _k = micro % len(keep)
                (keep_w * _cpo_keep_kl(_keep_logits(keep[_k]), keep_ref[_k][0].to(device), keep_ref[_k][1].to(device)) / grad_accum).backward()
            ep_loss += float((pref_loss + nll_w * nll_loss).detach().item()) * len(chunk)
            ep_n += len(chunk)
            micro += 1
            if micro % grad_accum == 0 or (start + bs >= len(order) and ep == epochs - 1):
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                _opt_steps += 1
                if start + bs < len(order):
                    _slice(ep, start + bs, ep_loss, ep_n)  # 勾配をためていない区切りでだけ保存する
        print(f'   [Phase3:CPO] epoch {ep + 1}/{epochs} avg_loss={ep_loss / max(1, ep_n):.4f}')
        if ep + 1 < epochs and micro % grad_accum == 0:
            _slice(ep + 1, 0, 0.0, 0)

    post_acc = _eval_pref_acc(train_idx)
    h_post = _eval_pref_acc(hold_idx) if hold_idx else None
    cpo_val_loss = float(eval_fn())
    post_pn = None
    if pre_pn is not None:
        post_pn = _score_prohib_and_num_errors(model, tokenizer, prohib_num_eval_items, cfg,
                                               init_bs=cpo_inf_bs, max_new_toks=128)
        model.config.use_cache = False
        print(f"🛡️ [Phase3:CPO] Dev 禁止/数字チェック: 禁止エラー {pre_pn['prohib_errs']}→{post_pn['prohib_errs']} / "
              f"数字エラー {pre_pn['num_errs']}→{post_pn['num_errs']}")
    adopted, why = _cpo_adoption(pre_acc, post_acc, h_pre, h_post, post_p2_loss, cpo_val_loss,
                                 max_val_inc, min_pref_acc, require_improvement, pre_pn, post_pn,
                                 n_holdout=len(hold_idx) if hold_idx else None,
                                 holdout_tol_pairs=int(cpo_cfg.get('holdout_drop_tolerance_pairs', 1)))
    if h_post is not None:
        print(f'🔎 [Phase3:CPO] 検証用(禁止・数字) 選好正解率 {h_pre:.1%} → {h_post:.1%}（{len(hold_idx)} 組）')
    if not adopted and why:
        print(f'↩️ [Phase3:CPO] {why}（pref_acc {pre_acc:.1%}→{post_acc:.1%}, eval_loss {post_p2_loss:.4f}→{cpo_val_loss:.4f}）→ 見送り')
    dt = time.time() - t0
    if adopted:
        print(f'✅ [Phase3:CPO] 採用: pref_acc {pre_acc:.1%} → {post_acc:.1%} | eval_loss {post_p2_loss:.4f} → {cpo_val_loss:.4f} ({cpo_val_loss - post_p2_loss:+.4f}) | 所要 {dt:.1f}s')
        final_loss = cpo_val_loss
    else:
        set_peft_model_state_dict(model, backup_sd)
        print(f'↩️ [Phase3:CPO] 安全ゲートにより見送り (eval_loss={cpo_val_loss:.4f} vs 上限{post_p2_loss + max_val_inc:.4f}, pref_acc={post_acc:.1%}) → Phase 2ベスト維持')
        final_loss = post_p2_loss

    del backup_sd, optimizer, scheduler
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()
    if prof is not None:
        prof.mark('Phase3:CPO選好最適化')
    return final_loss, post_acc, adopted


def _opsd_pick_sources(rows: list, n: int, seed: int, exclude_keys=None) -> list:
    """OPSD の原文を方向ごとに均等に選ぶ（学習データ・リーク除外済みの行だけ。正解訳が繰り返しを含む行は使わない）。"""
    import collections, random
    exclude_keys = exclude_keys or set()
    by_dir, seen = collections.defaultdict(list), set()
    for r in rows:
        k = (r.get('src_lang'), r.get('tgt_lang'), (r.get('source') or '').strip())
        if not k[2] or not (r.get('target') or '').strip() or k in seen or k in exclude_keys:
            continue
        if _has_repetition_loop(r['target']) or len(r['source']) > 220:
            continue
        seen.add(k)
        by_dir[f'{k[0]}->{k[1]}'].append(r)
    rng = random.Random(seed)
    for v in by_dir.values():
        rng.shuffle(v)
    out, dirs = [], sorted(by_dir)
    i = 0
    while len(out) < n and any(by_dir[d] for d in dirs):
        d = dirs[i % len(dirs)]
        if by_dir[d]:
            out.append(by_dir[d].pop())
        i += 1
    return out


def _opsd_teacher_prefix(row: dict) -> str:
    """先生役のプロンプト: 生徒と同じ形式に、学習データの正解訳を用語集（原文 => 訳）として見せる（特権情報）。
    モデルは学習で用語集つきの形式を見ているので、新しい書式を覚えさせる必要がない。"""
    g = [[row['source'], row['target']]] + [x for x in (row.get('glossary') or []) if len(x) >= 2][:2]
    return _build_pfml3_prefix({**row, 'glossary': g}, drop_glossary=False)


def _opsd_topk_kl(student_logits, t_idx, t_lp, mask):
    """先生の上位 k 候補だけで測る KL(先生||生徒)。先生の確率は上位 k で正規化し直す（オフライン蒸留の標準形）。
    student_logits: [B,T,V] / t_idx,t_lp: [B,T,k] / mask: [B,T]（1 = 訳の位置）"""
    import torch
    s_lp = torch.log_softmax(student_logits.float(), dim=-1).gather(-1, t_idx)
    t_lp = t_lp.float()
    t_lp = t_lp - torch.logsumexp(t_lp, dim=-1, keepdim=True)
    kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1)
    return (kl * mask).sum() / mask.sum().clamp(min=1)


def leak_keys_for_annealing(work_dir: str, pipe: dict) -> set:
    """Annealing の行もベンチ（Blind/Dev/CareRef/Glossary-50）と重なるものは使わない（念のため。prepare と同じ正規化）。"""
    import json, os, unicodedata
    def _n(t):
        return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '')).strip()
    keys = set()
    p2000 = os.path.join(work_dir, pipe.get('stat_eval_benchmark_file', 'eval_benchmark_2000.json'))
    if os.path.isfile(p2000):
        for it in json.load(open(p2000, encoding='utf-8')).get('items', []):
            keys.add((it['sl'], it['tl'], _n(it['src'])))
    p159 = os.path.join(work_dir, pipe.get('eval_benchmark_file', 'eval_benchmark_159.json'))
    if os.path.isfile(p159):
        b1 = json.load(open(p159, encoding='utf-8'))
        for sl, tl, s_ in b1.get('std_tests', []) + b1.get('unseen_tests', []):
            keys.add((sl, tl, _n(s_)))
    for r in (_care_ref_rows(work_dir) + _glossary50_rows(work_dir, pipe) + _field_reg_rows(work_dir, pipe) + _weak_area_rows(work_dir, pipe)
              + _fresh_judge_rows(work_dir) + _new_main_rows(work_dir)):
        keys.add((r['sl'], r['tl'], _n(r['src'])))
        if r.get('ref'):
            keys.add((r['tl'], r['sl'], _n(r['ref'])))
    return keys


def _polite_ja(t: str) -> bool:
    """日本語の訳がていねいな文か（です・ます・ください など）。"""
    return bool(re.search(r'(です|ます|ません|ました|でした|ください|下さい|でしょう|ましょう|ございます|いただけ|くださ|ますか|ですか|ですね|ますね|ですよ|ますよ|ませ)[。！？!?」』）)\s]*$', t.strip())
                or re.search(r'(です|ます|ません|ました|でした|ください|下さい)[。、かねよが]', t))


def _casual_ja(t: str) -> bool:
    """日本語の訳がくだけた話し方か（「〜だよ」「〜してね」「〜する？」など。体言止めや語だけの訳は含めない）。"""
    return not _polite_ja(t) and bool(re.search(r'(よ|ね|な|さ|ぞ|ぜ|わ|の|もん|じゃん|かい|だ|い|う|く|す|つ|ぬ|む|る|ぐ|ぶ|た|て|で|け|ろ|れ|え|お|かも|から|けど|し|ん|ちゃ|っと)[。！？!?…〜~」\s]*$', t))


def _annealing_extra_rows(work_dir: str, ann_cfg: dict, leak_keys: set | None = None) -> list:
    """仕上げ（Phase 4）に混ぜる追加の人訳（英語を軸に突き合わせた公開の人訳: ALT・SMOL）。
    rules の phase4_annealing.extra_files = [{"file": 名前, "max_rows": 数}]。ファイルは使う順に並べてあるので、
    評価と一致する行を除いたうえで先頭から max_rows 行だけ取る。ファイルが無ければその分は入れない（学習は止めない）。
    "rotate": true のファイルは、強化ラウンドの番号ごとに続きの所を使う（大きいファイルを何回かに分けて一巡させる。同じ回の再開では同じ行）。
    "polite_ja": true のファイルは、日本語への訳がくだけた話し方の行を入れない（会話集の約 2 割。入れると介護の文の訳まで「〜だよ」に寄る。2026-12-22 の 8 回目）。
    行には origin（出どころ）を残す。悪化したら extra_files を空にすれば、この分だけ外してやり直せる。"""
    import json, os, unicodedata
    def _n(t):
        return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '')).strip()
    out = []
    for spec in (ann_cfg.get('extra_files') or []):
        fn, cap = spec.get('file', ''), int(spec.get('max_rows', 0))
        path = os.path.join(work_dir, fn)
        if not fn or cap <= 0:
            continue
        if not os.path.isfile(path):
            print(f'⚠️ [Phase4:Annealing] 追加の人訳 {fn} が見つかりません（この分は入りません）', flush=True)
            continue
        rotate = bool(spec.get('rotate'))
        rows, skip, casual = [], 0, 0
        with open(path, encoding='utf-8') as f:
            for ln in f:
                if len(rows) >= cap and not rotate:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not (r.get('source') and r.get('target') and r.get('src_lang') and r.get('tgt_lang')):
                    continue
                if leak_keys and ((r['src_lang'], r['tgt_lang'], _n(r['source'])) in leak_keys
                                  or (r['tgt_lang'], r['src_lang'], _n(r['target'])) in leak_keys):
                    skip += 1
                    continue
                if spec.get('polite_ja') and r['tgt_lang'] == 'ja' and _casual_ja(r['target']):
                    casual += 1
                    continue
                rows.append({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'], 'target': r['target']})
        start = 0
        if rotate and len(rows) > cap:
            start = (int((_read_json_safe(os.path.join(work_dir, 'distill_rounds.json')) or {}).get('rounds', 0)) * cap) % len(rows)
            rows = (rows[start:] + rows[:start])[:cap]
        out.extend(rows)
        print(f'🌐 [Phase4:Annealing] 追加の人訳 {fn}: {len(rows)} 行' + (f'（{start + 1} 行目から）' if rotate else '')
              + f'（除外: ベンチと一致 {skip}' + (f'・くだけた訳 {casual}' if casual else '') + '）', flush=True)
    return out


def _forgotten_rows(model, rows: list, ref_dir: str, tok_fn, collator, rc: dict, use_bf16: bool, has_cuda: bool, leak_keys: set | None = None) -> list:
    """仕上げ（Phase 4）に足す「忘れた文」。学習データの rows のうち、いまの重みでの損失（1 語あたり）が基準のアダプター
    （ref_dir = 本番）より min_gap 以上大きい行を、差の大きい順に max_rows まで返す（方向が偏らないよう 1 行ずつ取る）。
    追加学習の強さを下げてから始めるラウンドや CPO で一緒に落ちた現場の言い方を、仕上げで思い出させるため。評価の問題は使わない。
    重みは必ず元に戻す。読めない・計算できないときは空（仕上げは続ける）。"""
    import os, unicodedata
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    def _n(t):
        return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '')).strip()
    ref_p, cap, gap_min = os.path.join(ref_dir, 'adapter_model.safetensors'), int(rc.get('max_rows', 0)), float(rc.get('min_gap', 0.05))
    if not rows or cap <= 0 or not os.path.isfile(ref_p):
        return []
    uniq = {}
    for r in rows:
        k, back = (r['src_lang'], r['tgt_lang'], _n(r['source'])), (r['tgt_lang'], r['src_lang'], _n(r['target']))
        if not (leak_keys and (k in leak_keys or back in leak_keys)):
            uniq.setdefault(k, r)
    rows = list(uniq.values())
    feats = [tok_fn(r, is_train=False) for r in rows]
    # 長さの近い行をまとめ、1 束の大きさ（行数 × いちばん長い行）を max_tokens 以下にする
    lim, batches = int(rc.get('max_tokens', 4096)), []
    for i in sorted(range(len(rows)), key=lambda i: len(feats[i]['input_ids'])):
        if batches and (len(batches[-1]) + 1) * len(feats[i]['input_ids']) <= lim:
            batches[-1].append(i)
        else:
            batches.append([i])
    dev, was_training = next(model.parameters()).device, model.training
    cur = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

    def _losses():
        out = [0.0] * len(rows)
        with torch.no_grad():
            for ix in batches:
                b = {k: v.to(dev) for k, v in collator([feats[i] for i in ix]).items()}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(has_cuda and use_bf16)):
                    lg = model(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
                lab = b['labels'][:, 1:]
                ce = torch.nn.functional.cross_entropy(lg[:, :-1].float().transpose(1, 2), lab, ignore_index=-100, reduction='none')
                for i, v in zip(ix, (ce.sum(1) / (lab != -100).sum(1).clamp(min=1)).tolist()):
                    out[i] = v
                del lg, ce
        return out

    try:
        model.eval()
        now = _losses()
        set_peft_model_state_dict(model, load_file(ref_p))
        ref = _losses()
    except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError, KeyError) as e:
        print(f'⚠️ [Phase4:Annealing] 忘れた文を探せませんでした（この分は入りません）: {type(e).__name__}: {str(e)[:160]}', flush=True)
        return []
    finally:
        set_peft_model_state_dict(model, cur)
        model.train(was_training)
        if has_cuda:
            torch.cuda.empty_cache()
    by = {}
    for i, r in enumerate(rows):
        if now[i] - ref[i] >= gap_min:
            by.setdefault(f"{r['src_lang']}->{r['tgt_lang']}", []).append((now[i] - ref[i], i))
    qs = [sorted(v, reverse=True) for _, v in sorted(by.items())]
    picked = [q[j][1] for j in range(max(map(len, qs), default=0)) for q in qs if j < len(q)][:cap]
    n_dir = {}
    for i in picked:
        k = f"{rows[i]['src_lang']}->{rows[i]['tgt_lang']}"
        n_dir[k] = n_dir.get(k, 0) + 1
    print(f'🧠 [Phase4:Annealing] 忘れた文: 介護の学習データ {len(rows)} 行の損失は 本番 {sum(ref) / len(ref):.3f} → いま {sum(now) / len(now):.3f}。'
          f'{gap_min:g} 以上離れた {sum(map(len, qs))} 行から {len(picked)} 行を仕上げに足します {n_dir}', flush=True)
    return [{'src_lang': rows[i]['src_lang'], 'tgt_lang': rows[i]['tgt_lang'], 'source': rows[i]['source'], 'target': rows[i]['target']} for i in picked]


def _add_prompt_history(rows: list, frac: float, seed: int = 20261222, max_chars: int = 40) -> list:
    """アプリの形で学習するとき、日本語とネパール語の行の割合 frac に「前の会話」を 1〜3 組付ける（アプリが履歴を付けるのはこの方向だけ）。
    履歴は同じ方向の短い行から選ぶ。学習するのは今の文の訳だけで、履歴は見せるだけ。学習用の形（train）のときは何もしない。"""
    import random
    if _PROMPT['form'] != 'app' or frac <= 0:
        return rows
    pool = {}
    for r in rows:
        if 'vi' not in (r['src_lang'], r['tgt_lang']) and len(r['source']) <= max_chars and len(r['target']) <= 2 * max_chars:
            pool.setdefault((r['src_lang'], r['tgt_lang']), []).append([r['source'], r['target']])
    rng, out = random.Random(seed), []
    for r in rows:
        ps = pool.get((r['src_lang'], r['tgt_lang'])) or []
        h = rng.sample(ps, rng.randint(1, 3)) if len(ps) >= 4 and rng.random() < frac else []
        out.append({**r, 'history': [x for x in h if x[0] != r['source']]})
    return out


def _run_phase4_annealing(model, ann_path: str, ann_cfg: dict, tok_fn, collator, ds_val, eval_fn, out_dir: str,
                          bs: int, grad_accum: int, use_bf16: bool, has_cuda: bool, cpu_workers: int, ta_params: set,
                          leak_keys: set | None = None, extra_rows: list | None = None) -> dict:
    """[Drive v4 準拠] Phase 4 Annealing。戻り値: {'adopted', 'pre', 'post', 'rows', ...}。失敗・悪化時は重みを戻す。"""
    import gc, json, os, shutil, time, unicodedata
    import torch
    from datasets import Dataset
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import Trainer, TrainingArguments
    def _n(t):
        return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '')).strip()
    t0 = time.time()
    rows = []
    skipped = 0
    with open(ann_path, encoding='utf-8') as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not (r.get('source') and r.get('target')):
                continue
            if leak_keys and ((r['src_lang'], r['tgt_lang'], _n(r['source'])) in leak_keys
                              or (r['tgt_lang'], r['src_lang'], _n(r['target'])) in leak_keys):
                skipped += 1
                continue
            rows.append({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source'], 'target': r['target']})
    n_extra = len(extra_rows or []) if rows else 0
    if rows and extra_rows:
        rows = rows + list(extra_rows)
    info = {'rows': len(rows), 'extra_rows': n_extra, 'skipped_bench': skipped, 'adopted': False}
    if not rows:
        info['status'] = 'no_rows'
        return info
    rows = _add_prompt_history(rows, float(ann_cfg.get('prompt_history_frac', 0.0)))
    n_hist = sum(1 for r in rows if r.get('history'))
    if n_hist:
        info['history_rows'] = n_hist
        print(f'💬 [Phase4:Annealing] アプリと同じ「前の会話」を {n_hist} 行に付けました', flush=True)
    backup = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    ann_dir = os.path.join(out_dir, 'ckpt_reboot_v4_p4_anneal')
    try:
        pre = float(eval_fn())
        print(f'🧊 [Phase4:Annealing] 人手の実対訳 {len(rows)} 行で仕上げ（除外: ベンチと一致 {skipped}）| 基準 eval_loss {pre:.4f}', flush=True)
        ds = Dataset.from_list(rows).map(tok_fn, fn_kwargs={'is_train': True, 'phase_parity': 1}, remove_columns=list(rows[0].keys()))
        for _mn, _m in model.named_modules():
            if isinstance(_m, torch.nn.Dropout) and 'lora_dropout' in _mn:
                _m.p = float(ann_cfg.get('dropout', _m.p))
        kw = dict(output_dir=ann_dir, num_train_epochs=float(ann_cfg.get('num_train_epochs', 1)),
                  per_device_train_batch_size=bs, gradient_accumulation_steps=grad_accum,
                  learning_rate=float(ann_cfg.get('learning_rate', 1.5e-5)), warmup_ratio=float(ann_cfg.get('warmup_ratio', 0.1)),
                  weight_decay=float(ann_cfg.get('weight_decay', 0.02)), max_grad_norm=float(ann_cfg.get('max_grad_norm', 0.5)),
                  bf16=use_bf16, fp16=False, logging_steps=25, eval_strategy='no', save_strategy='no', report_to='none',
                  seed=int(ann_cfg.get('seed', 2026121904)), remove_unused_columns=False, disable_tqdm=True,
                  dataloader_num_workers=min(4, cpu_workers), dataloader_pin_memory=has_cuda, group_by_length=True)
        nef = float(ann_cfg.get('neftune_noise_alpha', 0.0))
        if nef > 0:
            kw['neftune_noise_alpha'] = nef
        kw = {k: v for k, v in kw.items() if k in ta_params}
        Trainer(model=model, args=TrainingArguments(**kw), train_dataset=ds, data_collator=collator).train()
        post = float(eval_fn())
        max_inc = float(ann_cfg.get('max_val_loss_increase', 0.015))
        info.update(pre=round(pre, 4), post=round(post, 4), max_inc=max_inc, sec=round(time.time() - t0, 1))
        if post <= pre + max_inc:
            info['adopted'] = True
            print(f'✅ [Phase4:Annealing] 採用: eval_loss {pre:.4f} → {post:.4f}（上限 +{max_inc}）| 所要 {info["sec"]:.0f}s', flush=True)
        else:
            set_peft_model_state_dict(model, backup)
            print(f'↩️ [Phase4:Annealing] 見送り: eval_loss {pre:.4f} → {post:.4f}（上限 +{max_inc} 超え）→ 直前の重みに戻しました', flush=True)
    except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError) as e:
        set_peft_model_state_dict(model, backup)
        info['status'] = f'error: {type(e).__name__}: {str(e)[:160]}'
        print(f"⚠️ [Phase4:Annealing] エラーのため直前の重みに戻しました: {info['status']}", flush=True)
    finally:
        shutil.rmtree(ann_dir, ignore_errors=True)
        del backup
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
    return info


def _run_phase3_opsd(model, tokenizer, src_rows: list, opsd_cfg: dict, max_seq_len: int, eval_fn, base_loss: float,
                     use_bf16: bool, has_cuda: bool, stop_ids, inf_bs: int, val_rows: list, cfg: dict = None,
                     prohib_num_eval_items: list = None, exclude_keys=None, anchor_rows: list = None,
                     anchor_adapter: str = None, focus_rows: list = None, ckpt=None):
    """[ColabMagi 2026-12-19] オンポリシー自己蒸留（OPSD, arXiv 2601.18734 の翻訳版）＋先生の上位候補の事前保存（オフライン蒸留）。
    1) いまのモデルが普段のプロンプトで訳す（生徒の訳 = オンポリシー）
    2) 同じモデルに正解訳を用語集として見せたプロンプト（先生役）で、生徒の訳の各位置の上位 k 候補の確率を 1 回だけ計算して保存
    3) 生徒（普段のプロンプト）をその確率に近づける。崩れ（繰り返し）防止に正解訳の NLL を混ぜる（データ由来の接頭辞の混合）
    採否: VAL の eval_loss 悪化が上限以内・Dev の禁止/数字エラーが増えない・取り置きの VAL を訳した chrF++ が上がり、
    繰り返しが増えないときだけ採る。採らなければ学習前の重みに戻す。戻り値 (final_loss, adopted, info)。
    [ColabMagi 2026-12-20] 本番を先生にした錨（いかり）蒸留: anchor_rows（介護以外の一般文）について、生徒の訳の各位置を
    本番アダプター（anchor_adapter）が普段のプロンプトで見た上位 k 候補へ近づける。介護に寄せた学習で一般文の訳（FLORES）が
    本番より崩れるのを防ぐ。採否には「一般文の chrF++ が下がらない」を足す。"""
    import gc, math, os, random, time
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    info = {'status': 'skipped'}
    if not opsd_cfg.get('enabled', False) or not src_rows:
        return base_loss, False, info
    t0 = time.time()
    seed = int(opsd_cfg.get('seed', 2026121905))
    n_src = int(opsd_cfg.get('n_sources', 800))
    top_k = int(opsd_cfg.get('top_k', 16))
    epochs = int(opsd_cfg.get('num_train_epochs', 1))
    lr = float(opsd_cfg.get('learning_rate', 5e-6))
    nll_w = float(opsd_cfg.get('nll_weight', 0.5))
    bs = max(1, int(opsd_cfg.get('batch_size', 2)))
    grad_accum = max(1, int(opsd_cfg.get('grad_accum', 8)))
    max_new = int(opsd_cfg.get('max_new_tokens', 160))
    max_val_inc = float(opsd_cfg.get('max_val_loss_increase', 0.02))
    n_val = int(opsd_cfg.get('val_chrf_items', 240))
    device = next(model.parameters()).device
    tag_ids = tokenizer('<|plamo:tag|>', add_special_tokens=False).input_ids or [tokenizer.eos_token_id]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # 重点ラウンド: 前回の判定で落ちた分野（学習データのうち、その分野のルールが当てはまる原文）を半分まで混ぜる
    f_rows = _opsd_pick_sources(focus_rows, int(n_src * float(opsd_cfg.get('focus_share', 0.5))), seed + 3, exclude_keys) if focus_rows else []
    _fk = {(r.get('src_lang'), r.get('tgt_lang'), (r.get('source') or '').strip()) for r in f_rows}
    rows = f_rows + _opsd_pick_sources(src_rows, n_src - len(f_rows), seed, set(exclude_keys or set()) | _fk)
    if not rows:
        return base_loss, False, info
    if f_rows:
        print(f'🎯 [Phase3:OPSD] 前回の判定で弱かった分野の文 {len(f_rows)} 件を重点に混ぜます（全 {len(rows)} 件）')
    anc_cfg = opsd_cfg.get('anchor') or {}
    a_rows, a_val = [], []
    if anchor_rows and anchor_adapter and anc_cfg.get('enabled', False) and os.path.isfile(os.path.join(anchor_adapter, 'adapter_config.json')):
        _src_keys = {(r.get('src_lang'), r.get('tgt_lang'), (r.get('source') or '').strip()) for r in rows}
        _pool = _opsd_pick_sources(anchor_rows, int(anc_cfg.get('n_sources', 400)) + int(anc_cfg.get('val_items', 200)),
                                   seed + 7, set(exclude_keys or set()) | _src_keys)
        a_val = _pool[:int(anc_cfg.get('val_items', 200))]
        a_rows = _pool[len(a_val):]

    # 取り置き VAL（学習に使っていない文）を訳した chrF++ と繰り返しの数。採否の主指標
    import sacrebleu
    vr = list(val_rows)
    random.Random(seed + 1).shuffle(vr)
    vr = vr[:n_val]

    def _val_score():
        if not vr:
            return None
        hyps = _translate_batched_safe(model, tokenizer, [_build_pfml3_prefix({**r, 'glossary': []}) for r in vr], stop_ids,
                                       init_bs=inf_bs, max_new_toks=max_new, label='OPSD:VAL')
        model.config.use_cache = False
        hyps = [(h or '').strip() for h in hyps]
        return {'chrf': round(sacrebleu.corpus_chrf(hyps, [[r['target'] for r in vr]], word_order=2).score, 3),
                'rep': sum(1 for h in hyps if _has_repetition_loop(h))}

    def _anchor_score():
        if not a_val:
            return None
        hyps = _translate_batched_safe(model, tokenizer, [_build_pfml3_prefix({**r, 'glossary': []}) for r in a_val], stop_ids,
                                       init_bs=inf_bs, max_new_toks=max_new, label='OPSD:一般文')
        model.config.use_cache = False
        hyps = [(h or '').strip() for h in hyps]
        return round(sacrebleu.corpus_chrf(hyps, [[r['target'] for r in a_val]], word_order=2).score, 3)

    # [ColabMagi 2026-12-21] 再開: 生徒の訳・先生の候補・学習前の点が保存済みなら作り直さず、学習の続きから始める
    _rows_sig = __import__('hashlib').sha1(repr([(r.get('src_lang'), r.get('tgt_lang'), r.get('source')) for r in rows + a_rows + a_val + vr]
                                                ).encode('utf-8')).hexdigest()[:16]
    _part = ckpt.partial('opsd') if ckpt is not None else {}
    _saved = ckpt.get_obj(ckpt.ITEMS) if _part else None
    _pre_sd = ckpt.get_tensors(ckpt.PRE) if _part else None
    if _part and (_part.get('sig') != _rows_sig or not _saved or _pre_sd is None or set(_pre_sd) != set(get_peft_model_state_dict(model))):
        print('ℹ️ [Phase3:OPSD] 途中保存の原文がいまと違うので、自己蒸留は最初からやり直します')
        if _pre_sd is not None and set(_pre_sd) == set(get_peft_model_state_dict(model)):
            _cur_sd = get_peft_model_state_dict(model)
            set_peft_model_state_dict(model, {k: v.to(_cur_sd[k].dtype) for k, v in _pre_sd.items()})
        _part, _saved, _pre_sd = {}, None, None
    def _batch(seqs):
        ml = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        am = torch.zeros((len(seqs), ml), dtype=torch.long)
        for i, x in enumerate(seqs):
            ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
            am[i, :len(x)] = 1
        return ids.to(device), am.to(device)

    if _part:
        items, pre_v, pre_a, pre_pn = _saved['items'], _saved['pre_v'], _saved['pre_a'], _saved['pre_pn']
        info.update(_saved.get('info') or {})
        base_loss = float(_part.get('base_loss', base_loss))  # 基準は学習前に測った値（いまの重みは途中まで進んでいる）
        anc_items = [x for x in items if x['anchor']]
        print(f"⏯️ [Phase3:OPSD] 学習の続きから再開: {int(_part['next'])}/{len(items)} 件目から（生徒の訳・先生の候補は保存済み）", flush=True)
    else:
        pre_v = _val_score()
        pre_a = _anchor_score()
        pre_pn = None
        if cfg is not None and prohib_num_eval_items:
            pre_pn = _score_prohib_and_num_errors(model, tokenizer, prohib_num_eval_items, cfg, init_bs=inf_bs, max_new_toks=128)
            model.config.use_cache = False

        # 1) 生徒の訳（オンポリシー）。錨の一般文も同じく生徒が訳す
        gens = _translate_batched_safe(model, tokenizer, [_build_pfml3_prefix({**r, 'glossary': []}) for r in rows + a_rows], stop_ids,
                                       init_bs=inf_bs, max_new_toks=max_new, label='OPSD:生徒')
        model.config.use_cache = False
        items = []
        for n_r, (r, g) in enumerate(zip(rows + a_rows, gens)):
            is_anchor = n_r >= len(rows)
            g = (g or '').strip()
            if not g:
                continue
            s_p = tokenizer(_build_pfml3_prefix({**r, 'glossary': []}), add_special_tokens=True).input_ids
            t_p = s_p if is_anchor else tokenizer(_opsd_teacher_prefix(r), add_special_tokens=True).input_ids
            y = tokenizer(g, add_special_tokens=False).input_ids + tag_ids
            ref = tokenizer(r['target'].strip(), add_special_tokens=False).input_ids + tag_ids
            if len(t_p) + len(y) > max_seq_len or len(s_p) + max(len(y), len(ref)) > max_seq_len:
                continue
            items.append({'s_p': s_p, 't_p': t_p, 'y': y, 'ref': ref, 'same': g == r['target'].strip(), 'anchor': is_anchor})
        if not items:
            return base_loss, False, info

        # 2) 先生役（正解訳を用語集で見せた同じモデル）の上位 k 候補を 1 回だけ計算して CPU に保存 → 学習中は先生の計算なし
        def _teacher_topk(its):
            model.eval()
            with torch.no_grad():
                for i in range(0, len(its), bs * 2):
                    ch = its[i:i + bs * 2]
                    ids, am = _batch([x['t_p'] + x['y'] for x in ch])
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(has_cuda and use_bf16)):
                        lg = model(input_ids=ids, attention_mask=am).logits
                    for j, x in enumerate(ch):
                        a = len(x['t_p']) - 1
                        pos = lg[j, a:a + len(x['y'])].float()
                        lp = torch.log_softmax(pos, dim=-1)
                        v, ix = lp.topk(top_k, dim=-1)
                        x['t_lp'], x['t_ix'] = v.half().cpu(), ix.int().cpu()
                    del lg
            if has_cuda:
                torch.cuda.empty_cache()

        _teacher_topk([x for x in items if not x['anchor']])
        anc_items = [x for x in items if x['anchor']]
        if anc_items:
            # 錨: 本番アダプターを別名で読み、先生として切り替えて計算 → すぐ外して生徒（default）に戻す
            _cur = getattr(model, 'active_adapter', 'default')
            _cur = _cur if isinstance(_cur, str) else 'default'
            _req = {n: p.requires_grad for n, p in model.named_parameters()}
            try:
                model.load_adapter(anchor_adapter, adapter_name='magi_anchor', is_trainable=False)
                model.set_adapter('magi_anchor')
                _teacher_topk(anc_items)
            finally:
                model.set_adapter(_cur)
                if 'magi_anchor' in getattr(model, 'peft_config', {}):
                    model.delete_adapter('magi_anchor')
                for n, p in model.named_parameters():
                    if n in _req:
                        p.requires_grad_(_req[n])
        _self = [x for x in items if not x['anchor']]
        agree = sum(int(x['t_ix'][t, 0].item() == x['y'][t]) for x in _self for t in range(len(x['y']))) / max(1, sum(len(x['y']) for x in _self))
        a_agree = (sum(int(x['t_ix'][t, 0].item() == x['y'][t]) for x in anc_items for t in range(len(x['y'])))
                   / max(1, sum(len(x['y']) for x in anc_items))) if anc_items else None
        info.update({'sources': len(rows), 'items': len(_self), 'same_as_ref': sum(x['same'] for x in _self),
                     'teacher_top1_agree': round(agree, 3), 'anchor_items': len(anc_items),
                     'anchor_top1_agree': (round(a_agree, 3) if a_agree is not None else None)})
        print(f"🧑‍🏫 [Phase3:OPSD] 生徒の訳 {len(_self)} 件（正解と同じ {info['same_as_ref']} 件）・先生の上位 {top_k} 候補を保存"
              f"（先生の 1 位が生徒の語と一致 {agree:.1%}）")
        if anc_items:
            print(f"⚓ [Phase3:OPSD] 本番を先生にした一般文 {len(anc_items)} 件（本番の 1 位が生徒の語と一致 {a_agree:.1%}）"
                  f"・一般文の確認用 {len(a_val)} 文")

    if _part:
        backup_sd = {k: v.clone() for k, v in _pre_sd.items()}
    else:
        backup_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        if ckpt is not None:  # ここまで（訳と先生の計算）を残す。学習の最中に切れても作り直さない
            ckpt.put_tensors(ckpt.PRE, backup_sd)
            ckpt.put_obj(ckpt.ITEMS, {'items': items, 'pre_v': pre_v, 'pre_a': pre_a, 'pre_pn': pre_pn,
                                      'info': {k: v for k, v in info.items() if k != 'status'}})
            ckpt.save_slice(model, 'opsd', {'sig': _rows_sig, 'ep': 0, 'next': 0, 'micro': 0, 'opt_steps': 0, 'base_loss': base_loss,
                                            'tot_kl': 0.0, 'tot_nll': 0.0, 'nb': 0})
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(opsd_cfg.get('weight_decay', 0.01)))
    total = max(1, math.ceil(len(items) * epochs / (bs * grad_accum)))
    warm = max(1, int(total * 0.1))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: (st + 1) / warm if st < warm else
                                            max(0.1, 0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total - warm)))))
    rng = random.Random(seed + 2)
    model.train()
    opt.zero_grad()
    micro, tot_kl, tot_nll, nb = 0, 0.0, 0.0, 0
    _opt_steps = 0
    if _part:
        if _part.get('has_opt'):
            ckpt.restore_opt(opt)
        import warnings as _w_ck
        with _w_ck.catch_warnings():
            _w_ck.simplefilter('ignore')
            for _ in range(int(_part.get('opt_steps') or 0)):
                sch.step()
        micro, _opt_steps = int(_part.get('micro') or 0), int(_part.get('opt_steps') or 0)
        tot_kl, tot_nll, nb = float(_part.get('tot_kl') or 0.0), float(_part.get('tot_nll') or 0.0), int(_part.get('nb') or 0)
    for ep in range(epochs):
        order = list(range(len(items)))
        rng.shuffle(order)
        _from = 0
        if _part:
            if ep < int(_part.get('ep') or 0):
                continue
            if ep == int(_part.get('ep') or 0):
                _from = int(_part.get('next') or 0)
        for st in range(_from, len(order), bs):
            ch = [items[k] for k in order[st:st + bs]]
            ids, am = _batch([x['s_p'] + x['y'] for x in ch])
            L = ids.shape[1]
            t_ix = torch.zeros((len(ch), L, top_k), dtype=torch.long)
            t_lp = torch.zeros((len(ch), L, top_k), dtype=torch.float32)
            msk = torch.zeros((len(ch), L), dtype=torch.float32)
            for j, x in enumerate(ch):
                a = len(x['s_p']) - 1
                n = len(x['y'])
                t_ix[j, a:a + n] = x['t_ix'].long()
                t_lp[j, a:a + n] = x['t_lp'].float()
                msk[j, a:a + n] = 1.0
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(has_cuda and use_bf16)):
                lg = model(input_ids=ids, attention_mask=am).logits
                kl = _opsd_topk_kl(lg, t_ix.to(device), t_lp.to(device), msk.to(device))
                del lg
                loss = kl
                if nll_w > 0:
                    rids, ram = _batch([x['s_p'] + x['ref'] for x in ch])
                    lab = rids.clone()
                    for j, x in enumerate(ch):
                        lab[j, :len(x['s_p'])] = -100
                        lab[j, len(x['s_p']) + len(x['ref']):] = -100
                    nll = model(input_ids=rids, attention_mask=ram, labels=lab).loss
                    loss = kl + nll_w * nll
                    tot_nll += float(nll.detach())
            (loss / grad_accum).backward()
            tot_kl += float(kl.detach())
            nb += 1
            micro += 1
            if micro % grad_accum == 0 or (st + bs >= len(order) and ep == epochs - 1):
                torch.nn.utils.clip_grad_norm_(trainable, float(opsd_cfg.get('max_grad_norm', 1.0)))
                opt.step()
                sch.step()
                opt.zero_grad()
                _opt_steps += 1
                if ckpt is not None and st + bs < len(order) and ckpt.tick(
                        model, 'opsd', {'sig': _rows_sig, 'ep': ep, 'next': st + bs, 'micro': micro, 'opt_steps': _opt_steps,
                                        'base_loss': base_loss, 'tot_kl': tot_kl, 'tot_nll': tot_nll, 'nb': nb}, optimizer=opt):
                    model.train()
        print(f'   [Phase3:OPSD] epoch {ep + 1}/{epochs} KL={tot_kl / max(1, nb):.4f}' + (f' NLL={tot_nll / max(1, nb):.4f}' if nll_w > 0 else ''))
    model.eval()
    del opt, sch
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    post_loss = float(eval_fn())
    post_v = _val_score()
    post_a = _anchor_score()
    post_pn = None
    if pre_pn is not None:
        post_pn = _score_prohib_and_num_errors(model, tokenizer, prohib_num_eval_items, cfg, init_bs=inf_bs, max_new_toks=128)
        model.config.use_cache = False
    why = ''
    if post_loss > base_loss + max_val_inc:
        why = f'eval_loss 悪化が上限超え（+{post_loss - base_loss:.4f} > +{max_val_inc}）'
    elif pre_pn is not None and (post_pn['prohib_errs'] > pre_pn['prohib_errs'] or post_pn['num_errs'] > pre_pn['num_errs']):
        why = f"Dev 禁止/数字エラーが増えた（禁止 {pre_pn['prohib_errs']}→{post_pn['prohib_errs']} / 数字 {pre_pn['num_errs']}→{post_pn['num_errs']}）"
    elif pre_v is not None and post_v['rep'] > pre_v['rep']:
        why = f"VAL の繰り返しが増えた（{pre_v['rep']}→{post_v['rep']}）"
    elif pre_v is not None and post_v['chrf'] <= pre_v['chrf'] + float(opsd_cfg.get('min_chrf_gain', 0.0)):
        why = f"VAL の chrF++ が上がらない（{pre_v['chrf']}→{post_v['chrf']}）"
    elif pre_a is not None and post_a < pre_a - float(anc_cfg.get('max_chrf_drop', 0.0)):
        why = f"一般文の chrF++ が下がった（{pre_a}→{post_a}）"
    adopted = not why
    info.update({'status': 'adopted' if adopted else 'rejected', 'reason': why, 'eval_loss': [round(base_loss, 4), round(post_loss, 4)],
                 'val_chrf': [pre_v and pre_v['chrf'], post_v and post_v['chrf']], 'val_rep': [pre_v and pre_v['rep'], post_v and post_v['rep']],
                 'dev_pn': [pre_pn and pre_pn['total_errs'], post_pn and post_pn['total_errs']],
                 'anchor_chrf': [pre_a, post_a], 'sec': round(time.time() - t0, 1)})
    msg = (f"VAL chrF++ {info['val_chrf'][0]}→{info['val_chrf'][1]}（{len(vr)} 文）・繰り返し {info['val_rep'][0]}→{info['val_rep'][1]}・"
           f"eval_loss {base_loss:.4f}→{post_loss:.4f}" + (f"・一般文 chrF++ {pre_a}→{post_a}" if pre_a is not None else ''))
    if adopted:
        print(f'✅ [Phase3:OPSD] 採用: {msg} | 所要 {info["sec"]:.0f}s')
        final = post_loss
    else:
        set_peft_model_state_dict(model, backup_sd)
        print(f'↩️ [Phase3:OPSD] 見送り（{why}）: {msg} → 学習前の重みに戻しました')
        final = base_loss
    del backup_sd
    return final, adopted, info


PHASE1_CACHE_FILE = 'phase1_cache.json'


def _phase1_row_keys(path: str) -> set:
    """Phase 1 学習ファイルの行を短いハッシュの集合にする（前回の Phase 1 を使い回せるかの比較用）。"""
    import hashlib, json
    out = set()
    with open(path, encoding='utf-8') as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            k = f"{r.get('src_lang')}|{r.get('tgt_lang')}|{r.get('source')}|{r.get('target')}"
            out.add(hashlib.sha1(k.encode('utf-8')).hexdigest()[:12])
    return out


def _phase1_dir_keys(path: str):
    """(方向, 原文) と (逆方向, 訳文) のハッシュ集合。データ準備の VAL 衝突チェック（3.1）と同じ基準で、
    いまの VAL が前回の Phase 1 で学習済みでないかを確かめるために使う。"""
    import hashlib, json

    def _h(a, b, c):
        return hashlib.sha1(f'{a}|{b}|{(c or "").strip()}'.encode('utf-8')).hexdigest()[:12]
    kf, kr = set(), set()
    with open(path, encoding='utf-8') as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            kf.add(_h(r.get('src_lang'), r.get('tgt_lang'), r.get('source')))
            kr.add(_h(r.get('tgt_lang'), r.get('src_lang'), r.get('target')))
    return kf, kr


def _phase1_cache_fingerprint(cfg: dict, rt: dict, work_dir: str, bs_pair=None) -> str:
    """Phase 1 の結果を左右する設定（モデル・LoRA・Phase1 の学習設定・バッチ・精度・評価用ベンチ）のハッシュ。"""
    import hashlib, json, os
    tr = cfg.get('training') or {}
    parts = {
        'model': (cfg.get('pipeline') or {}).get('model_id'), 'rev': os.environ.get('MAGI_MODEL_REVISION', ''),
        'lora': cfg.get('lora'), 'p1': tr.get('phase1'), 'seq': tr.get('max_seq_len'),
        'bs': list(bs_pair) if bs_pair else [rt.get('train_bs'), rt.get('grad_accum')], 'bf16': bool(rt.get('use_bf16')),
        'fp16': os.environ.get('MAGI_FP16', ''),
    }
    if _PROMPT['form'] != 'train':
        parts['prompt_form'] = _PROMPT['form']
    h = hashlib.sha1(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8'))
    for fn in ('eval_benchmark_2000.json', 'eval_benchmark_159.json', 'eval_benchmark_care_ref_200.jsonl'):
        fp = os.path.join(work_dir, fn)
        if os.path.isfile(fp):
            with open(fp, 'rb') as f:
                h.update(hashlib.sha1(f.read()).digest())
    return h.hexdigest()[:16]


def _phase1_cache_check(cache: dict, fp: str, cur_keys: set, val_keys, max_diff_ratio: float):
    """前回の Phase 1 を使い回せるか。(ok, 理由) を返す。
    条件: 設定・ベンチが同じ / Phase 1 の行の出入りがそれぞれ max_diff_ratio 以下 / いまの VAL の文が前回の Phase 1 に無い。"""
    if not cache:
        return False, '保存済みの Phase 1 なし'
    if cache.get('fingerprint') != fp:
        return False, '設定・モデル・ベンチが前回と違う'
    old = set(cache.get('row_keys') or [])
    if not old or not cur_keys:
        return False, '行の記録なし'
    removed, added = len(old - cur_keys), len(cur_keys - old)
    lim = max_diff_ratio * len(cur_keys)
    if removed > lim or added > lim:
        return False, f'Phase 1 のデータが変わった（減 {removed} / 増 {added} 行 > 許容 {int(lim)} 行）'
    v_kf, v_kr = val_keys
    o_kf, o_kr = set(cache.get('kf') or []), set(cache.get('kr') or [])
    if not o_kf:
        return False, 'VAL 照合用の記録なし'
    leak = len(o_kf & (v_kf | v_kr)) + len(o_kr & v_kf)
    if leak:
        return False, f'いまの検証用の文 {leak} 件が前回の Phase 1 で学習済み'
    return True, f'Phase 1 のデータ差 減 {removed} / 増 {added} 行（許容 {int(lim)} 行）'


ROUND_CKPT_DIR = 'round_ckpt'  # 強化ラウンド（cpo ステージ）の途中保存。ステージが最後まで終われば消す
_FAST_SAVE = None  # run_stage が入れる関数（Colab でドライブが使えるとき）: 途中保存・訳の控えをドライブへ写す。速いので細かく呼ぶ
_MID_SAVE = None  # run_stage が入れる関数（Colab など保管場所と直接やり取りできる環境）: 途中保存を保管場所へ送る。None なら途中保存しない


class _RoundCkpt:
    """強化ラウンドの途中保存と再開。
    Colab は画面を閉じると 90 分ほどで切れることがあり、cpo ステージは 1 枚の T4 で約 80 分かかる（2026-12-21 に
    CPO 2 回ぶんの学習が保存前に消えた）。CPO の各回・自己蒸留が終わるたびに重みと進み具合を残し、次の実行は続きから始める。
    別のラウンド・別のデータ・別の設定の途中保存は、指紋が合わないので使わない。保存や読込に失敗しても学習は止めない。"""
    WEIGHTS, STATE = 'weights.safetensors', 'state.json'

    def __init__(self, work_dir: str, fingerprint: str, enabled: bool):
        import os
        self.dir = os.path.join(work_dir, ROUND_CKPT_DIR)
        self.fp, self.enabled, self.state = fingerprint, bool(enabled), {}

    @staticmethod
    def fingerprint(work_dir: str, files: list, cfg_parts: dict, round_no: int) -> str:
        import hashlib, json, os
        h = hashlib.sha256()
        h.update(json.dumps(cfg_parts, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8'))
        h.update(f'|round={round_no}|'.encode())
        for fn in files:
            fp = fn if os.path.isabs(fn) else os.path.join(work_dir, fn)
            h.update(os.path.basename(fp).encode('utf-8'))
            if os.path.isfile(fp):
                with open(fp, 'rb') as f:
                    for b in iter(lambda: f.read(1 << 20), b''):
                        h.update(b)
            else:
                h.update(b'<none>')
        return h.hexdigest()[:20]

    def load(self, model) -> dict:
        """指紋が合う途中保存があれば重みを model に入れ、進み具合を返す。無ければ {}。"""
        if not self.enabled:
            return {}
        import json, os
        try:
            sp, wp = os.path.join(self.dir, self.STATE), os.path.join(self.dir, self.WEIGHTS)
            if not (os.path.isfile(sp) and os.path.isfile(wp)):
                return {}
            st = json.load(open(sp, encoding='utf-8'))
            if st.get('fingerprint') != self.fp:
                print('ℹ️ [途中保存] 別のラウンド・データ・設定のものなので使いません（最初からやり直します）')
                return {}
            from peft import get_peft_model_state_dict, set_peft_model_state_dict
            from safetensors.torch import load_file
            sd = load_file(wp)
            cur = get_peft_model_state_dict(model)
            if set(sd) != set(cur) or any(tuple(sd[k].shape) != tuple(cur[k].shape) for k in sd):
                print('⚠️ [途中保存] 重みの形が合わないので使いません（最初からやり直します）')
                return {}
            set_peft_model_state_dict(model, {k: v.to(cur[k].dtype) for k, v in sd.items()})
            self.state = st
            _pt = st.get('partial') or {}
            print(f"⏯️ [途中保存] 前回の続きから再開します（済み: {st.get('done')}・CPO 採用 {st.get('cpo_passes', 0)} 回"
                  + (f"・{_pt.get('tag')} の学習の途中（{_pt.get('ep', 0) + 1} 周目の {_pt.get('next', 0)} 組目から）" if _pt else '')
                  + f"・保存 {st.get('saved_at')}）", flush=True)
            return st
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [途中保存] 読み込めないので最初からやり直します: {type(e).__name__}: {str(e)[:160]}')
            self.state = {}
            return {}

    def save(self, model, done: list, _fast: bool = False, **state) -> bool:
        """いまの重みと進み具合を残す（保管場所へ送る関数があるときだけ）。
        _fast=True: ドライブへ写すだけ（保管場所へは送らない。数秒で済むので細かく残せる）。"""
        if not self.enabled or _MID_SAVE is None:
            return False
        if _fast and _FAST_SAVE is None:
            return False
        import json, os, time
        try:
            from peft import get_peft_model_state_dict
            from safetensors.torch import save_file
            os.makedirs(self.dir, exist_ok=True)
            sp = os.path.join(self.dir, self.STATE)
            if os.path.isfile(sp):
                os.remove(sp)  # 重みを書き終えるまでは「途中保存なし」に見えるようにする
            save_file({k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()},
                      os.path.join(self.dir, self.WEIGHTS))
            state.setdefault('partial', None)  # 段が済んだ保存では「学習の最中」の記録を消す（save_slice だけが入れる）
            self.state = dict(self.state, **state, done=list(done), fingerprint=self.fp,
                              saved_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            with open(sp + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(self.state, f, ensure_ascii=False, default=str)
            os.replace(sp + '.tmp', sp)
            t0 = time.time()
            self._t_fast = time.time()
            if _FAST_SAVE is not None:
                try:
                    _FAST_SAVE(ROUND_CKPT_DIR)
                except Exception as _fe:  # noqa: BLE001
                    print(f'⚠️ [ドライブ] 写しを省略: {type(_fe).__name__}: {str(_fe)[:120]}', flush=True)
            if _fast:
                return True
            self._t_last = time.time()
            _MID_SAVE(f"cpo 途中保存（済み: {','.join(done)}）")
            print(f'💾 [途中保存] {done} まで保存しました（{time.time() - t0:.0f} 秒）。ここで切れても、次の実行はこの続きから始まります', flush=True)
            return True
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [途中保存] 保存を省略（学習は続けます）: {type(e).__name__}: {str(e)[:200]}', flush=True)
            return False

    def clear(self) -> None:
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    # ---- [ColabMagi 2026-12-21] 学習の最中の保存（時間ごと）。Colab は 30〜70 分で切れることがあり、1 回の CPO は約 30 分かかる ----
    SLICE_S = 480.0  # この秒数ごとに、学習の最中でも重み・最適化器・進み具合を残す（train_reboot_v1 が設定値で上書き）
    PRE, OPT, ROWS, ITEMS = 'pass_pre.safetensors', 'opt.pt', 'cpo_rows.json', 'opsd_items.pt'

    def _p(self, name: str) -> str:
        import os
        return os.path.join(self.dir, name)

    def slice_due(self) -> bool:
        import time
        if not self.enabled or _MID_SAVE is None:
            return False
        if not hasattr(self, '_t_last'):
            self._t_last = time.time()
        return time.time() - self._t_last >= float(self.SLICE_S)

    FAST_S = 150.0  # ドライブへの写しの間隔（秒）。保管場所への保存（SLICE_S）より細かい

    def fast_due(self) -> bool:
        import time
        if not self.enabled or _MID_SAVE is None or _FAST_SAVE is None:
            return False
        if not hasattr(self, '_t_fast'):
            self._t_fast = time.time()
        return time.time() - self._t_fast >= float(self.FAST_S)

    def tick(self, model, tag: str, meta: dict, optimizer=None) -> bool:
        """学習の区切りごとに呼ぶ: 時間が来ていれば保管場所へ保存、そうでなくてもドライブの間隔が来ていればドライブへ写す。"""
        if self.slice_due():
            return self.save_slice(model, tag, meta, optimizer=optimizer)
        if self.fast_due():
            return self.save_slice(model, tag, meta, optimizer=optimizer, fast=True)
        return False

    def partial(self, tag: str) -> dict:
        """再開: この段（tag）の学習が途中まで進んだ記録があれば返す。無ければ {}。"""
        pt = (self.state or {}).get('partial') or {}
        return dict(pt) if (self.enabled and pt.get('tag') == tag) else {}

    def save_slice(self, model, tag: str, meta: dict, optimizer=None, fast: bool = False) -> bool:
        """学習の最中の保存。済みの段（done）はそのまま、partial にこの段の進み具合を書く。"""
        import os, time
        try:
            if optimizer is not None:
                import torch
                # 乱数の状態も残す（ドロップアウトの並びを、切れなかったときと同じにするため）
                torch.save({'opt': optimizer.state_dict(), 'rng': torch.get_rng_state(),
                            'cuda_rng': (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)},
                           self._p(self.OPT) + '.tmp')
                os.replace(self._p(self.OPT) + '.tmp', self._p(self.OPT))
            elif os.path.isfile(self._p(self.OPT)):
                os.remove(self._p(self.OPT))
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [途中保存] 最適化器を残せないので、この回の保存を省略: {type(e).__name__}: {str(e)[:160]}', flush=True)
            return False
        return self.save(model, list((self.state or {}).get('done') or []), _fast=fast,
                         partial=dict(meta, tag=tag, has_opt=optimizer is not None))

    def restore_opt(self, optimizer) -> bool:
        """最適化器と乱数の状態を、学習の最中の保存から戻す。"""
        blob = self.get_obj(self.OPT)
        if not isinstance(blob, dict) or 'opt' not in blob:
            return False
        try:
            import torch
            optimizer.load_state_dict(blob['opt'])
            if blob.get('rng') is not None:
                torch.set_rng_state(blob['rng'])
            if blob.get('cuda_rng') is not None and torch.cuda.is_available():
                try:
                    torch.cuda.set_rng_state_all(blob['cuda_rng'])
                except Exception:  # noqa: BLE001  GPU の枚数が前回と違うなど
                    pass
            return True
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [途中保存] 最適化器を戻せません（新しい最適化器で続けます）: {type(e).__name__}: {str(e)[:120]}')
            return False

    def put_tensors(self, name: str, sd: dict) -> None:
        import os
        try:
            from safetensors.torch import save_file
            os.makedirs(self.dir, exist_ok=True)
            save_file({k: v.detach().cpu().contiguous() for k, v in sd.items()}, self._p(name))
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [途中保存] {name} を残せません: {type(e).__name__}: {str(e)[:120]}')

    def get_tensors(self, name: str):
        import os
        try:
            from safetensors.torch import load_file
            return load_file(self._p(name)) if os.path.isfile(self._p(name)) else None
        except Exception:  # noqa: BLE001
            return None

    def put_obj(self, name: str, obj) -> None:
        import json, os
        try:
            os.makedirs(self.dir, exist_ok=True)
            if name.endswith('.json'):
                with open(self._p(name) + '.tmp', 'w', encoding='utf-8') as f:
                    json.dump(obj, f, ensure_ascii=False)
            else:
                import torch
                torch.save(obj, self._p(name) + '.tmp')
            os.replace(self._p(name) + '.tmp', self._p(name))
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [途中保存] {name} を残せません: {type(e).__name__}: {str(e)[:120]}')

    def get_obj(self, name: str):
        """指紋が合った途中保存（load 済み）のときだけ読む。"""
        import json, os
        if not self.state or not os.path.isfile(self._p(name)):
            return None
        try:
            if name.endswith('.json'):
                with open(self._p(name), encoding='utf-8') as f:
                    return json.load(f)
            import torch
            return torch.load(self._p(name), map_location='cpu', weights_only=False)
        except Exception as e:  # noqa: BLE001
            print(f'⚠️ [途中保存] {name} を読めません: {type(e).__name__}: {str(e)[:120]}')
            return None


def train_reboot_v1(
    work_dir: str = DEFAULT_WORK_DIR,
    out_dir: str = DEFAULT_OUT_DIR,
    cpo_only: bool = False,
):
    """セル3：ベース PLaMo 3 から真っさらな LoRA (r=32, alpha=64) を3フェーズ（Phase1統合→Phase2介護仕上げ→Phase3 CPO）学習する。
    cpo_only=True（[ColabMagi 2026-12-19] 強化ラウンド）: いまの候補アダプターを読み、Phase 1/2 を飛ばして Phase 3 CPO だけをやり直す
    （自己蒸留ペア・オンポリシー誤訳を含む。採否チェックに落ちたら重みは元のまま）。"""
    _install_plamo_kv_fix()
    import gc, inspect, json, os, shutil, time, warnings, torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, EarlyStoppingCallback
    from peft import LoraConfig, get_peft_model

    warnings.filterwarnings('ignore', message='.*following kwargs may not be supported.*')
    _prof = _PhaseProfiler('Cell3:RebootTrain')
    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    lora_cfg = cfg['lora']
    tr_cfg = cfg['training']

    MODEL_ID = pipe['model_id']
    P1_JSONL = os.path.join(out_dir, pipe['train_phase1_jsonl'])
    P2_JSONL = os.path.join(out_dir, pipe['train_phase2_jsonl'])
    VAL_JSONL = os.path.join(out_dir, pipe['val_jsonl_name'])
    for req_p in (P1_JSONL, P2_JSONL, VAL_JSONL):
        assert os.path.exists(req_p), f'❌ 学習データが見つかりません: {req_p}（先にセル2を実行してください）'

    import sys as _sys
    for _attr in ('last_traceback', 'last_value', 'last_exc'):
        if hasattr(_sys, _attr):
            try:
                setattr(_sys, _attr, None)
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rt = _configure_runtime_resources(torch)
    has_cuda, gpu_name, gpu_vram_gb, use_bf16, cpu_workers = (
        rt['has_cuda'], rt['gpu_name'], rt['vram_gb'], rt['use_bf16'], rt['cpu_workers']
    )
    train_dtype = torch.bfloat16 if use_bf16 else torch.float32
    per_dev_bs, eval_bs, grad_accum = rt['train_bs'], rt['eval_bs'], rt['grad_accum']

    print(f'🚀 Clean-Slate Reboot v1 学習開始 | Base={MODEL_ID} | LoRA r={lora_cfg["r"]}, alpha={lora_cfg["lora_alpha"]} | GPU={gpu_name} ({gpu_vram_gb:.1f}GB)')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=train_dtype, device_map=({'': 0} if has_cuda else 'cpu'), trust_remote_code=True,
    )
    base_model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(lora_cfg['r']),
        lora_alpha=int(lora_cfg['lora_alpha']),
        lora_dropout=float(lora_cfg['lora_dropout']),
        bias=lora_cfg['bias'],
        task_type=lora_cfg['task_type'],
        target_modules=list(lora_cfg['target_modules']),
    )
    # [2026-12-19] 前回の Phase 1（3.2 万行×2 周・T4 で約 2 時間）を、データと設定がほぼ同じなら使い回す
    p1_reuse_cfg = tr_cfg.get('phase1_reuse') or {}
    p1_cache_path = os.path.join(work_dir, PHASE1_CACHE_FILE)
    p1_cache_adp = os.path.join(work_dir, pipe['phase1_adapter_name'])
    p1_fp = _phase1_cache_fingerprint(cfg, rt, work_dir)
    p1_cur_keys = _phase1_row_keys(P1_JSONL) if not cpo_only else set()
    p1_reused, p1_cache = False, {}
    if not cpo_only and p1_reuse_cfg.get('enabled', True):
        if os.path.isfile(p1_cache_path) and os.path.isfile(os.path.join(p1_cache_adp, 'adapter_config.json')):
            with open(p1_cache_path, encoding='utf-8') as _cf:
                p1_cache = json.load(_cf)
        # 実効バッチ（1 枚あたり × 勾配累積）が同じなら、分け方が違っても同じ学習 → 前回の分け方の指紋も受け入れる
        _eff = int(rt.get('train_bs') or 1) * int(rt.get('grad_accum') or 1)
        _alt_fps = {_phase1_cache_fingerprint(cfg, rt, work_dir, (b, _eff // b)) for b in range(1, _eff + 1) if _eff % b == 0}
        _fp_cmp = p1_cache.get('fingerprint') if p1_cache.get('fingerprint') in _alt_fps else p1_fp
        _ok, _why = _phase1_cache_check(p1_cache, _fp_cmp, p1_cur_keys, _phase1_dir_keys(VAL_JSONL),
                                        float(p1_reuse_cfg.get('max_diff_ratio', 0.02)))
        p1_reused = _ok
        print(f"{'♻️' if _ok else 'ℹ️'} [Phase1] 前回の Phase 1 を{'使い回します' if _ok else '使い回しません'}: {_why}")
    if cpo_only or p1_reused:
        from peft import PeftModel as _PeftModel
        _cur_adp = p1_cache_adp if p1_reused else os.path.join(work_dir, pipe['output_adapter_name'])
        assert os.path.isfile(os.path.join(_cur_adp, 'adapter_config.json')), f'❌ 強化ラウンドの元になるアダプターがありません: {_cur_adp}'
        model = _PeftModel.from_pretrained(base_model, _cur_adp, is_trainable=True)
        if cpo_only:
            print(f'🔁 [強化ラウンド] いまの候補アダプターから Phase 3 CPO だけをやり直します: {_cur_adp}')
    else:
        model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()
    _prof.mark('ベースモデル＋新規LoRA初期化')

    tok_fn = _make_tokenize_fn(tokenizer, int(tr_cfg['max_seq_len']))
    collator = _make_pad_collator(tokenizer)

    map_procs = cpu_workers
    _kim = bool(rt.get('keep_in_memory', False))
    print(f"⚡ メモリ/ディスク最適化: RAM={rt.get('ram_gb', 0):.1f}GB | keep_in_memory={_kim} | fast_cache={rt.get('fast_cache_dir')}")
    ds_p1 = ds_p2 = None
    if not cpo_only:
        if not p1_reused:
            raw_p1 = load_dataset('json', data_files=P1_JSONL, split='train', keep_in_memory=_kim)
            ds_p1 = raw_p1.map(tok_fn, fn_kwargs={'is_train': True, 'phase_parity': 0}, remove_columns=raw_p1.column_names, num_proc=map_procs, keep_in_memory=_kim)
        raw_p2 = load_dataset('json', data_files=P2_JSONL, split='train', keep_in_memory=_kim)
        ds_p2 = raw_p2.map(tok_fn, fn_kwargs={'is_train': True, 'phase_parity': 1}, remove_columns=raw_p2.column_names, num_proc=map_procs, keep_in_memory=_kim)
    raw_val = load_dataset('json', data_files=VAL_JSONL, split='train', keep_in_memory=_kim)
    ds_val = raw_val.map(tok_fn, fn_kwargs={'is_train': False}, remove_columns=raw_val.column_names, num_proc=min(4, map_procs), keep_in_memory=_kim)
    _prof.mark('データセット読込・トークナイズ')

    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())

    def _run_phase(phase_name: str, ds_train, p_cfg: dict, ckpt_subdir: str):
        ckpt_dir_abs = os.path.join(out_dir, ckpt_subdir)
        if os.path.exists(ckpt_dir_abs):
            shutil.rmtree(ckpt_dir_abs)
        cur_bs, cur_eval_bs, cur_accum = per_dev_bs, eval_bs, grad_accum
        for _mname, _m in model.named_modules():
            if isinstance(_m, torch.nn.Dropout) and 'lora_dropout' in _mname:
                _m.p = float(p_cfg['dropout'])

        def _make_tr(cbs, cebs, cacc):
            steps_ep = max(1, len(ds_train) // max(1, cbs * cacc))
            evals_per_ep = max(1, int(p_cfg.get('evals_per_epoch', 3)))
            eval_iv = max(20, steps_ep // evals_per_ep)
            nef_alpha = float(p_cfg.get('neftune_noise_alpha', 0.0))
            ls_factor = float(p_cfg.get('label_smoothing_factor', 0.0))
            kw = dict(
                output_dir=os.path.join(out_dir, ckpt_subdir),
                num_train_epochs=p_cfg['num_train_epochs'],
                per_device_train_batch_size=cbs,
                per_device_eval_batch_size=cebs,
                eval_accumulation_steps=4,
                prediction_loss_only=True,
                gradient_accumulation_steps=cacc,
                learning_rate=p_cfg['learning_rate'],
                lr_scheduler_type='cosine_with_min_lr' if 'lr_scheduler_kwargs' in ta_params else 'cosine',
                warmup_ratio=p_cfg['warmup_ratio'],
                weight_decay=p_cfg['weight_decay'],
                max_grad_norm=p_cfg['max_grad_norm'],
                fp16=False,
                bf16=use_bf16,
                tf32=use_bf16,
                optim='adamw_torch_fused' if has_cuda else 'adamw_torch',
                group_by_length=True,
                dataloader_num_workers=cpu_workers,
                dataloader_pin_memory=has_cuda,
                dataloader_persistent_workers=(cpu_workers > 0),
                dataloader_prefetch_factor=4,
                logging_steps=25,
                eval_strategy='steps',
                eval_steps=eval_iv,
                save_strategy='steps',
                save_steps=eval_iv,
                save_total_limit=max(2, int(p_cfg.get('checkpoint_avg_top_k', 0))),
                load_best_model_at_end=True,
                metric_for_best_model='eval_loss',
                greater_is_better=False,
                disable_tqdm=True,
                report_to='none',
                remove_unused_columns=False,
            )
            if 'lr_scheduler_kwargs' in ta_params:
                kw['lr_scheduler_kwargs'] = {'min_lr_rate': 0.1}
            if ls_factor > 0.0:
                kw['label_smoothing_factor'] = ls_factor
            if nef_alpha > 0.0:
                kw['neftune_noise_alpha'] = nef_alpha
            if 'eval_strategy' not in ta_params and 'evaluation_strategy' in ta_params:
                kw['evaluation_strategy'] = kw.pop('eval_strategy')
            kw = {k: v for k, v in kw.items() if k in ta_params}
            lp_ratio = float(p_cfg.get('loraplus_lr_ratio', 1.0))
            tr_cls = _make_loraplus_trainer_cls(Trainer, lr_ratio=lp_ratio)
            return tr_cls(
                model=model,
                args=TrainingArguments(**kw),
                train_dataset=ds_train,
                eval_dataset=ds_val,
                data_collator=collator,
                callbacks=[EarlyStoppingCallback(
                    early_stopping_patience=p_cfg['early_stopping_patience'],
                    early_stopping_threshold=p_cfg['early_stopping_threshold'],
                )],
            )

        trainer = _make_tr(cur_bs, cur_eval_bs, cur_accum)
        pre_l = None
        for ev_try in range(3):
            try:
                pre_l = float(trainer.evaluate()['eval_loss'])
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_e:
                del trainer
                gc.collect()
                if has_cuda:
                    torch.cuda.empty_cache()
                if 'out of memory' not in str(oom_e).lower() or ev_try == 2 or cur_eval_bs <= 2:
                    raise
                cur_eval_bs = max(2, cur_eval_bs // 2)
                print(f'⚠️ [{phase_name}] 評価OOM検出 → EvalBS半減: {cur_eval_bs}')
                trainer = _make_tr(cur_bs, cur_eval_bs, cur_accum)
        print(f'📊 [{phase_name}] 学習前 eval_loss: {pre_l:.4f} (n={len(ds_train)}, ep={p_cfg["num_train_epochs"]}, lr={p_cfg["learning_rate"]})')
        assert pre_l < float(tr_cfg['pre_eval_loss_max']), f'❌ 異常な初期eval_loss ({pre_l:.4f})'

        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        pre_train_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        t0 = time.time()
        for attempt in range(3):
            try:
                trainer.train()
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_e:
                del trainer
                gc.collect()
                if has_cuda:
                    torch.cuda.empty_cache()
                if 'out of memory' not in str(oom_e).lower() or attempt == 2 or cur_bs <= 2:
                    del pre_train_sd
                    raise
                set_peft_model_state_dict(model, pre_train_sd)
                cur_bs = max(2, cur_bs // 2)
                cur_eval_bs = max(4, cur_eval_bs // 2)
                cur_accum *= 2
                if hasattr(model, 'gradient_checkpointing_enable'):
                    try:
                        model.gradient_checkpointing_enable()
                    except Exception:
                        pass
                print(f'⚠️ [{phase_name}] OOM検出 → 重み復元＋バッチ調整+GC有効化: TrainBS={cur_bs}x{cur_accum}, EvalBS={cur_eval_bs}')
                trainer = _make_tr(cur_bs, cur_eval_bs, cur_accum)
        del pre_train_sd

        post_l = float(trainer.evaluate()['eval_loss'])
        avg_top_k = int(p_cfg.get('checkpoint_avg_top_k', 0))
        if avg_top_k >= 2:
            avg_sd, used_ckpts = _average_top_lora_checkpoints(ckpt_dir_abs, getattr(trainer.state, 'log_history', []), top_k=avg_top_k)
            if avg_sd is not None:
                from peft import get_peft_model_state_dict, set_peft_model_state_dict
                backup_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                set_peft_model_state_dict(model, avg_sd)
                avg_l = float(trainer.evaluate()['eval_loss'])
                if avg_l <= post_l + 0.001:
                    print(f'   🧩 [{phase_name}] Top-{len(used_ckpts)} チェックポイント平均採用 {used_ckpts}: eval_loss {post_l:.4f} → {avg_l:.4f}')
                    post_l = avg_l
                else:
                    set_peft_model_state_dict(model, backup_sd)
                    print(f'   ↩️ [{phase_name}] チェックポイント平均見送り ({avg_l:.4f} > {post_l:.4f}) → 単体ベスト維持')
                del backup_sd, avg_sd
        dt = time.time() - t0
        print(f'✅ [{phase_name}] 完了: eval_loss {pre_l:.4f} → {post_l:.4f} ({post_l - pre_l:+.4f}) | 所要 {dt:.1f}s')
        del trainer
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        _prof.mark(f'{phase_name}学習')
        return pre_l, post_l

    if has_cuda:
        torch.cuda.reset_peak_memory_stats()

    if cpo_only:
        pre_p1 = post_p1 = pre_p2 = post_p2 = float('nan')  # Phase 3 の基準 loss は下で同条件に測り直す
    else:
        if p1_reused:
            pre_p1 = float(p1_cache.get('pre_p1', float('nan')))
            post_p1 = float(p1_cache.get('post_p1', float('nan')))
            print(f'♻️ [Phase1] 学習を省略（前回の Phase 1 の検証損失 {post_p1:.4f}）→ Phase 2 へ')
        else:
            pre_p1, post_p1 = _run_phase('Phase1:Unified33333', ds_p1, tr_cfg['phase1'], 'ckpt_reboot_v1_p1')
            p1_local = os.path.join(out_dir, pipe['phase1_adapter_name'])
            if os.path.exists(p1_local):
                shutil.rmtree(p1_local)
            model.save_pretrained(p1_local)
            tokenizer.save_pretrained(p1_local)
            if p1_reuse_cfg.get('enabled', True):  # 次回の使い回し用に work_dir（magi-store）へ残す
                try:
                    if os.path.exists(p1_cache_adp):
                        shutil.rmtree(p1_cache_adp)
                    shutil.copytree(p1_local, p1_cache_adp)
                    _p1kf, _p1kr = _phase1_dir_keys(P1_JSONL)
                    with open(p1_cache_path, 'w', encoding='utf-8') as _cf:
                        json.dump({'fingerprint': p1_fp, 'pre_p1': pre_p1, 'post_p1': post_p1,
                                   'row_keys': sorted(p1_cur_keys), 'kf': sorted(_p1kf), 'kr': sorted(_p1kr),
                                   'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')}, _cf)
                    print(f'💾 [Phase1] 次回の使い回し用に保存: {p1_cache_adp}')
                except OSError as _p1e:
                    print(f'⚠️ [Phase1] 使い回し用の保存を省略: {_p1e}')

        pre_p2, post_p2 = _run_phase('Phase2:CarePolish', ds_p2, tr_cfg['phase2'], 'ckpt_reboot_v1_p2')

    # Phase 3: Contrastive Preference Optimization (CPO) with SFT-aligned tokens, apples-to-apples VAL gate & OOM fallback
    final_loss, cpo_pref_acc, cpo_adopted = post_p2, 0.0, False
    cpo_cfg = tr_cfg.get('phase3_cpo', {}) or {}
    cpo_status = 'skipped_disabled'
    cpo_info = {}
    _ck, _ck_state, _ck_done = None, {}, set()
    if cpo_cfg.get('enabled', False):
        if cpo_only:  # 強化ラウンド: 前回の実行が途中で切れていれば、保存済みのところから続ける
            _adp_dir = os.path.join(work_dir, pipe['output_adapter_name'])
            _ck_files = [os.path.join(_adp_dir, _f) for _f in sorted(os.listdir(_adp_dir)) if _f.startswith('adapter_model')]
            _ck_files += [pipe.get('cpo_pairs_file') or '-', DISTILL_CPO_FILE, CLAUDE_CPO_FILE, DISTILL_FOCUS_FILE, P2_JSONL, VAL_JSONL]
            _ck = _RoundCkpt(work_dir, _RoundCkpt.fingerprint(
                work_dir, _ck_files,
                {'cpo': cpo_cfg, 'opsd': tr_cfg.get('phase3_opsd'), 'annealing': tr_cfg.get('phase4_annealing'),
                 'lora': lora_cfg, 'model': MODEL_ID, **({} if _PROMPT['form'] == 'train' else {'prompt_form': _PROMPT['form']})},
                int((_read_json_safe(os.path.join(work_dir, 'distill_rounds.json')) or {}).get('rounds', 0))), enabled=True)
            _RoundCkpt.SLICE_S = 60.0 * float(tr_cfg.get('round_ckpt_interval_min', 8))
            _ck_state = _ck.load(model)
            _ck_done = set(_ck_state.get('done') or [])
        # [ColabMagi 2026-12-21] 再開: 前回つくった CPO ペア（いまのモデルの誤訳で差し替え済み）があれば作り直さない。
        # 作り直すと、途中まで進んだ重みで誤訳を採り直すことになり、ペアが前回と変わってしまう
        _rows_cached = _ck.get_obj(_ck.ROWS) if (_ck is not None and _ck_state and 'cpo' not in _ck_done) else None
        _rows_cached = _rows_cached if (isinstance(_rows_cached, dict) and _rows_cached.get('rows')) else None
        _skip_onpol = 'cpo' in _ck_done or _rows_cached is not None
        cpo_rows, cpo_info = _load_cpo_pairs(work_dir, pipe)
        print(
            f"📥 [Phase3:CPO] ペア読込: {cpo_info.get('file')} | 読込{cpo_info['read']} / 使用{cpo_info['used']} "
            f"/ 不正{cpo_info['bad']} / ベンチ一致除外{cpo_info['leak_excluded']}"
        )
        # [Drive 12-19 準拠] CPO ファイルのペアの rejected を、いまのモデルが実際に出す誤訳に差し替える（誤っていないものはそのまま）
        if cpo_rows and cpo_cfg.get('on_policy_rejected', True) and not _skip_onpol:  # 再開で CPO が済みなら作り直さない
            try:
                cpo_rows, _opr = _build_on_policy_cpo_rows(model, tokenizer, cpo_rows, cfg,
                                                          init_bs=int(rt.get('inf_bs', 24)), max_new_toks=128)
                model.config.use_cache = False
                cpo_info['on_policy_rejected'] = _opr
                print(f"🧠 [Phase3:CPO] On-policy誤訳差し替え: {_opr['replaced']}/{_opr['total']}件（既存rejected維持: {_opr['kept_curated']}件）")
                cpo_rows, _pool_info = _select_cpo_pool(cpo_rows, cpo_cfg.get('claude_pool') or {}, int(cpo_cfg.get('seed', 2026121803)) + 53)
                if _pool_info:
                    cpo_info['claude_pool'] = _pool_info
                    print(f"🎯 [Phase3:CPO] 候補集 {_pool_info['pool']} 件から、いまのモデルが間違えた {_pool_info['hard']} 件 {_pool_info['hard_by_kind']} と"
                          f"間違えなかった {_pool_info['easy']} 件を使用 → CPO 全 {len(cpo_rows)} 件")
            except (torch.cuda.OutOfMemoryError, RuntimeError) as _opr_e:
                print(f'⚠️ [Phase3:CPO] rejected の差し替えを省略: {type(_opr_e).__name__}: {str(_opr_e)[:160]}')
                if has_cuda:
                    torch.cuda.empty_cache()
        if any(r.get('pool') and 'on_policy' not in r for r in cpo_rows):  # 差し替えを省略・再開したとき: 候補集は決まった数だけ使う
            _pc = cpo_cfg.get('claude_pool') or {}
            import random as _prnd
            _pl = [r for r in cpo_rows if r.get('pool')]
            _prnd.Random(int(cpo_cfg.get('seed', 2026121803)) + 53).shuffle(_pl)
            _pk = {id(r) for r in _pl[:int(_pc.get('fallback_total', 300))]}
            cpo_rows = [r for r in cpo_rows if not r.get('pool') or id(r) in _pk]
        # [ColabMagi 2026-12-18] 数字・禁止の対照ペアを学習データ（リーク・VAL 除外済み）から作って足す
        syn_cfg = cpo_cfg.get('synthetic_pairs') or {}
        if syn_cfg.get('enabled', True):
            _syn_src = _pair_sources(P2_JSONL, P1_JSONL)
            _have = {(r['src_lang'], r['tgt_lang'], r['source']) for r in cpo_rows}
            _syn_rows, _syn_counts = _build_synthetic_cpo_pairs(
                _syn_src, cfg.get('audit_inversion_rules', []),
                max_per_kind=int(syn_cfg.get('max_per_kind', 150)),
                seed=int(cpo_cfg.get('seed', 2026121803)) + 11, exclude_keys=_have,
            )
            del _syn_src
            cpo_rows = list(cpo_rows) + _syn_rows
            cpo_info['synthetic'] = _syn_counts
            print(f"🧪 [Phase3:CPO] 数字・禁止の対照ペアを追加: {_syn_counts}（合計 {len(_syn_rows)} 件）→ CPO 全 {len(cpo_rows)} 件")
        op_cfg = cpo_cfg.get('onpolicy_negatives') or {}
        if op_cfg.get('enabled', True) and not _skip_onpol:
            try:
                _op_src = _pair_sources(P2_JSONL, P1_JSONL)
                _tag_id = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
                _stop = list({t for t in [tokenizer.eos_token_id, _tag_id] if t is not None and t >= 0})
                _have_op = {(r['src_lang'], r['tgt_lang'], r['source']) for r in cpo_rows}
                _op_rows, _op_info = _build_onpolicy_cpo_pairs(
                    model, tokenizer, _op_src, cfg, _stop, init_bs=int(rt.get('inf_bs', 24)),
                    max_sources=int(op_cfg.get('max_sources', 800)),
                    seed=int(cpo_cfg.get('seed', 2026121803)) + 23, exclude_keys=_have_op,
                )
                del _op_src
                model.config.use_cache = False
                cpo_rows = list(cpo_rows) + _op_rows
                cpo_info['onpolicy'] = _op_info
                print(f"🎯 [Phase3:CPO] モデル自身の誤訳を不正解側にしたペア: 原文 {_op_info['sources']} 件中 "
                      f"{_op_info['failed']} 件 {_op_info['kinds']} → CPO 全 {len(cpo_rows)} 件")
            except (torch.cuda.OutOfMemoryError, RuntimeError) as _op_e:
                print(f'⚠️ [Phase3:CPO] オンポリシーの不正解例づくりを省略: {type(_op_e).__name__}: {str(_op_e)[:160]}')
                if has_cuda:
                    torch.cuda.empty_cache()
        # [2026-12-19] 介護の重点: 部位・体位の動詞などを実際に起きた取り違えに差し替えた訳を不正解側にする（学習データのみ）
        if _care_focus_cfg(cfg.get('data_prep') or {}).get('enabled', True):
            _cf_src = _pair_sources(P2_JSONL, P1_JSONL)
            _cf_rows, _cf_cnt = _care_focus_cpo_pairs(
                _cf_src, max_per_kind=int(_care_focus_cfg(cfg.get('data_prep') or {}).get('cpo_per_kind', 60)),
                seed=int(cpo_cfg.get('seed', 2026121803)) + 41,
                exclude_keys={(r['src_lang'], r['tgt_lang'], r['source']) for r in cpo_rows})
            del _cf_src
            cpo_rows = list(cpo_rows) + _cf_rows
            cpo_info['care_focus'] = _cf_cnt
            print(f"🩺 [Phase3:CPO] 部位・体位の取り違えを不正解側にしたペア: {_cf_cnt}（合計 {len(_cf_rows)} 件）→ CPO 全 {len(cpo_rows)} 件")
        # [2026-12-19] 長い文で同じ句を繰り返す癖・「。」が抜ける癖を直す CPO ペア（学習データのみ・FLORES/ベンチは使わない）
        rep_cfg = cpo_cfg.get('repetition_pairs') or {}
        if rep_cfg.get('enabled', True):
            try:
                _rp_src = _pair_sources(P2_JSONL, P1_JSONL)
                _have_rp = {(r['src_lang'], r['tgt_lang'], r['source']) for r in cpo_rows}
                _rs_rows, _rs_counts = _synth_repetition_pairs(
                    _rp_src, max_per_kind=int(rep_cfg.get('synth_per_kind', 150)),
                    seed=int(cpo_cfg.get('seed', 2026121803)) + 31, exclude_keys=_have_rp)
                _have_rp |= {(r['src_lang'], r['tgt_lang'], r['source']) for r in _rs_rows}
                _ro_rows, _ro_info = [], {'sources': 0, 'failed': 0, 'kinds': {}}
                if rep_cfg.get('onpolicy', True) and not _skip_onpol:
                    _tag_id2 = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
                    _stop2 = list({t for t in [tokenizer.eos_token_id, _tag_id2] if t is not None and t >= 0})
                    _ro_rows, _ro_info = _build_repetition_onpolicy_pairs(
                        model, tokenizer, _rp_src, _stop2, init_bs=int(rt.get('inf_bs', 24)),
                        max_sources=int(rep_cfg.get('onpolicy_max_sources', 600)),
                        seed=int(cpo_cfg.get('seed', 2026121803)) + 37, exclude_keys=_have_rp,
                        max_new_toks=int(rep_cfg.get('max_new_toks', 256)))
                    model.config.use_cache = False
                del _rp_src
                cpo_rows = list(cpo_rows) + _rs_rows + _ro_rows
                cpo_info['repetition'] = {'synthetic': _rs_counts, 'onpolicy': _ro_info}
                print(f"🔁 [Phase3:CPO] 繰り返し・句点抜けの対照ペア: 合成 {_rs_counts} / モデル自身の誤り 原文 {_ro_info['sources']} 件中 "
                      f"{_ro_info['failed']} 件 {_ro_info['kinds']} → CPO 全 {len(cpo_rows)} 件")
            except (torch.cuda.OutOfMemoryError, RuntimeError) as _rp_e:
                print(f'⚠️ [Phase3:CPO] 繰り返し対策ペアを省略: {type(_rp_e).__name__}: {str(_rp_e)[:160]}')
                if has_cuda:
                    torch.cuda.empty_cache()
        # [ColabMagi 2026-12-20] 崩壊防止: 正解側がモデル自身の訳（自己蒸留）のペアは、正解側が実対訳のペアの 4 倍まで
        _syn_ratio = float(cpo_cfg.get('max_synthetic_chosen_ratio', 4.0))
        _is_syn = [_is_synthetic_chosen(r) for r in cpo_rows]
        _n_real = sum(1 for x in _is_syn if not x)
        _n_syn = len(cpo_rows) - _n_real
        if _n_syn > _syn_ratio * _n_real:
            _keep = int(_syn_ratio * _n_real)
            _syn = sorted([r for r, x in zip(cpo_rows, _is_syn) if x], key=lambda r: -float(r.get('bt_chrf') or 0))[:_keep]
            cpo_rows = [r for r, x in zip(cpo_rows, _is_syn) if not x] + _syn
            print(f'⚖️ [Phase3:CPO] 作った訳が正解側のペア {_n_syn} 件 > 実対訳 {_n_real} 件 × {_syn_ratio:g} → {_keep} 件に制限')
        cpo_info['real_vs_synthetic_chosen'] = [_n_real, min(_n_syn, int(_syn_ratio * _n_real))]
        print(f"⚖️ [Phase3:CPO] 正解側の内訳: 実対訳 {_n_real} 件 : 作った訳（自己蒸留・Claude 作成） {cpo_info['real_vs_synthetic_chosen'][1]} 件"
              f"（上限 1:{_syn_ratio:g}）| 出どころ {cpo_info.get('origins') or {}}")
        if _rows_cached is not None:
            cpo_rows = list(_rows_cached['rows'])
            cpo_info.update({k: v for k, v in (_rows_cached.get('info') or {}).items() if k not in cpo_info or k in (
                'on_policy_rejected', 'claude_pool', 'real_vs_synthetic_chosen')})
            print(f'⏯️ [Phase3:CPO] 前回の実行でつくった CPO ペア {len(cpo_rows)} 件をそのまま使います（上の内訳は作り直しぶんで、使いません）', flush=True)
        elif _ck is not None and 'cpo' not in _ck_done and cpo_rows:
            try:
                json.dumps(cpo_rows, ensure_ascii=False)
                _ck.put_obj(_ck.ROWS, {'rows': cpo_rows, 'info': json.loads(json.dumps(cpo_info, ensure_ascii=False, default=str))})
            except (TypeError, ValueError) as _re:
                print(f'⚠️ [途中保存] CPO ペアを残せません（再開時は作り直します）: {str(_re)[:120]}')
        if not cpo_rows:
            cpo_status = 'skipped_no_pairs'
            print('⚠️ [Phase3:CPO] 有効だが使えるペアが0件 → スキップ（Phase 2 の結果を最終とします）')
        else:
            p2_cfg = tr_cfg['phase2']

            def _eval_val_loss_for_cpo():
                ev_bs_cur = eval_bs
                for ev_try in range(3):
                    ev_kw = dict(
                        output_dir=os.path.join(out_dir, 'ckpt_reboot_v1_p3_eval'),
                        per_device_eval_batch_size=ev_bs_cur,
                        eval_accumulation_steps=4,
                        prediction_loss_only=True,
                        fp16=False,
                        bf16=use_bf16,
                        tf32=use_bf16,
                        dataloader_num_workers=min(4, cpu_workers),
                        dataloader_pin_memory=has_cuda,
                        save_strategy='no',
                        disable_tqdm=True,
                        report_to='none',
                        remove_unused_columns=False,
                    )
                    ls_f = float(p2_cfg.get('label_smoothing_factor', 0.0))
                    if ls_f > 0.0:
                        ev_kw['label_smoothing_factor'] = ls_f
                    ev_kw = {k: v for k, v in ev_kw.items() if k in ta_params}
                    ev_tr = Trainer(model=model, args=TrainingArguments(**ev_kw), eval_dataset=ds_val, data_collator=collator)
                    try:
                        return float(ev_tr.evaluate()['eval_loss'])
                    except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_e:
                        if 'out of memory' not in str(oom_e).lower() or ev_try == 2 or ev_bs_cur <= 2:
                            raise
                        ev_bs_cur = max(2, ev_bs_cur // 2)
                        print(f'⚠️ [Phase3:CPO] 評価OOM検出 → EvalBS半減: {ev_bs_cur}')
                    finally:
                        del ev_tr
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()

            if _ck_state.get('p2_ref_loss') is not None:
                p2_ref_loss = float(_ck_state['p2_ref_loss'])  # 再開: 基準はこのラウンドの最初に測った値（いまの重みは途中まで進んでいる）
            else:
                p2_ref_loss = _eval_val_loss_for_cpo()
            if cpo_only:
                pre_p2 = post_p2 = p2_ref_loss
            print(f'📏 [Phase3:CPO] 基準 eval_loss（Phase 2 後・同条件再測定）: {p2_ref_loss:.4f}（Phase 2 記録値 {post_p2:.4f}）')
            if _ck is not None and not _ck_state:  # 学習の準備（誤訳の採取・基準の測定）が済んだ → ここで一度残す
                _ck.save(model, [], p2_ref_loss=p2_ref_loss)

            from peft import get_peft_model_state_dict, set_peft_model_state_dict
            p2_backup_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            cpo_err = None
            try:
                # [Drive 12-19 準拠] Dev159 のうち禁止文・数字を含む問題を CPO 採否のチェックに使う（Blind には触れない）
                _pn_eval_items = []
                _b159_p = os.path.join(work_dir, pipe.get('eval_benchmark_file', 'eval_benchmark_159.json'))
                if os.path.isfile(_b159_p):
                    with open(_b159_p, encoding='utf-8') as _bf:
                        _b159_d = json.load(_bf)
                    for _sl, _tl, _s in _b159_d.get('std_tests', []) + _b159_d.get('unseen_tests', []):
                        if _is_prohibition_or_number_row({'source': _s, 'target': ''}):
                            _pn_eval_items.append({'sl': _sl, 'tl': _tl, 'src': _s})
                if not _pn_eval_items:
                    _pn_eval_items = [{'sl': r['src_lang'], 'tl': r['tgt_lang'], 'src': r['source']}
                                      for r in cpo_rows if _is_prohibition_or_number_row(r)][:80]
                cpo_info['dev_prohib_num_items'] = len(_pn_eval_items)
                # [Drive v4 準拠] CPO を最大 2 回まで繰り返す（採用されたら、その結果を基準に次の回。不採用ならそこで止める）
                # [ColabMagi 2026-12-21 ユーザー「推奨で」] 上限を 4 回に。3 回目以降は「前の回で正しい訳を選ぶ率が 1 ポイント以上
                # 上がり、Phase 2 後からの eval_loss の悪化が上限の半分以内」のときだけ続ける（毎回の採否チェックはそのまま）
                _max_cpo_rounds = max(1, min(4, int(cpo_cfg.get('max_cpo_rounds', 1))))
                _prev_rd_acc = None
                _cur_ref_loss = p2_ref_loss
                final_loss, cpo_pref_acc, cpo_adopted = post_p2, 0.0, False
                _cpo_first, _ck_base = 1, {'p2_ref_loss': p2_ref_loss}
                _n_prev = int(_ck_state.get('cpo_passes') or 0)
                if _n_prev > 0:  # 再開: 採用済みの回までの結果を引き継ぐ
                    final_loss, cpo_pref_acc, cpo_adopted = float(_ck_state['cpo_loss']), float(_ck_state.get('cpo_pref_acc') or 0.0), True
                    _cur_ref_loss = final_loss
                    cpo_info['rounds_adopted'] = _n_prev
                    _cpo_first = _n_prev + 1
                    _prev_rd_acc = cpo_pref_acc
                    if _n_prev >= 2:  # 再開: 前回ここで「もう続けない」と決めていたら、同じ判断をする
                        _pa = _ck_state.get('cpo_prev_acc')
                        if not _cpo_more_passes_ok(_n_prev, cpo_pref_acc, _pa, final_loss, p2_ref_loss,
                                                   float(cpo_cfg.get('max_val_loss_increase', 0.02)),
                                                   float(cpo_cfg.get('more_passes_min_acc_gain', 0.01)))[0]:
                            _cpo_first = _max_cpo_rounds + 1
                _keep_rows = []
                if (cpo_cfg.get('keep') or {}).get('enabled') and os.path.isfile(P1_JSONL):  # 訳し方を変えたくない文は、ふだんの学習データから
                    with open(P1_JSONL, encoding='utf-8') as _f:
                        _keep_rows = [json.loads(_ln) for _ln in _f if _ln.strip()]
                for _cpo_rd in (range(_cpo_first, _max_cpo_rounds + 1) if 'cpo' not in _ck_done else ()):
                    _rd_loss, _rd_acc, _rd_adopted = _run_phase3_cpo(
                        model=model,
                        tokenizer=tokenizer,
                        cpo_rows=cpo_rows,
                        cpo_cfg=cpo_cfg,
                        max_seq_len=int(tr_cfg['max_seq_len']),
                        eval_fn=_eval_val_loss_for_cpo,
                        post_p2_loss=_cur_ref_loss,
                        use_bf16=use_bf16,
                        has_cuda=has_cuda,
                        prof=_prof,
                        cfg=cfg,
                        prohib_num_eval_items=_pn_eval_items,
                        ckpt=_ck,
                        ckpt_tag=f'cpo{_cpo_rd}',
                        keep_rows=_keep_rows,
                    )
                    if _max_cpo_rounds > 1:
                        print(f'🔁 [Phase3:CPO {_cpo_rd}/{_max_cpo_rounds} 回目] eval_loss={_rd_loss:.4f}, pref_acc={_rd_acc:.3f}, 採用={_rd_adopted}')
                    if not _rd_adopted:
                        break
                    final_loss, cpo_pref_acc, cpo_adopted = _rd_loss, _rd_acc, True
                    _cur_ref_loss = _rd_loss
                    cpo_info['rounds_adopted'] = _cpo_rd
                    _more_ok, _more_why = _cpo_more_passes_ok(_cpo_rd, _rd_acc, _prev_rd_acc, _rd_loss, p2_ref_loss,
                                                              float(cpo_cfg.get('max_val_loss_increase', 0.02)),
                                                              float(cpo_cfg.get('more_passes_min_acc_gain', 0.01)))
                    if _ck is not None and _cpo_rd < _max_cpo_rounds:  # 次の回の前に残す（最後の回は下でまとめて残す）
                        _ck.save(model, [f'cpo{_cpo_rd}'], cpo_passes=_cpo_rd, cpo_loss=_rd_loss, cpo_pref_acc=_rd_acc,
                                 cpo_prev_acc=_prev_rd_acc, **_ck_base)
                    _prev_rd_acc = _rd_acc
                    if not _more_ok:
                        if _cpo_rd < _max_cpo_rounds:
                            print(f'⏹️ [Phase3:CPO] {_cpo_rd} 回で止めます（{_more_why}）')
                        break
                cpo_status = 'adopted' if cpo_adopted else 'rejected_by_gate'
                if not cpo_adopted:
                    final_loss = post_p2
                if _ck is not None and 'cpo' not in _ck_done:  # CPO はここまで（不採用でも「済み」。やり直しても同じ結果になるため）
                    _ck.save(model, ['cpo'], cpo_passes=int(cpo_info.get('rounds_adopted') or 0), cpo_loss=final_loss,
                             cpo_pref_acc=cpo_pref_acc, **_ck_base)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as cpo_e:
                cpo_err = f'{type(cpo_e).__name__}: {str(cpo_e)[:200]}'
            if cpo_err is not None:
                set_peft_model_state_dict(model, p2_backup_sd)
                if int(_ck_state.get('cpo_passes') or 0) > 0:  # 再開後のエラー: 戻した重みは「採用済みの回まで」のもの
                    final_loss, cpo_pref_acc, cpo_adopted = float(_ck_state['cpo_loss']), float(_ck_state.get('cpo_pref_acc') or 0.0), True
                    cpo_info['rounds_adopted'] = int(_ck_state['cpo_passes'])
                    cpo_status = 'adopted'
                else:
                    final_loss, cpo_pref_acc, cpo_adopted = post_p2, 0.0, False
                    cpo_status = 'error'
                print(f'⚠️ [Phase3:CPO] 実行時エラーのためスキップし、CPO の前の重みに戻しました: {cpo_err}')
            # [ColabMagi 2026-12-19] オンポリシー自己蒸留（OPSD）: CPO のあとに足し、採否の基準を満たしたときだけ残す
            opsd_cfg = tr_cfg.get('phase3_opsd') or {}
            if 'opsd' in _ck_done:  # 再開: 自己蒸留は前回の実行で済んでいる（重みは途中保存から読み込み済み）
                cpo_info['opsd'] = _ck_state.get('opsd')
                final_loss = float(_ck_state.get('final_loss', final_loss))
                print(f"⏯️ [Phase3:OPSD] 前回の実行で済み（{(cpo_info.get('opsd') or {}).get('status')}）→ 仕上げへ")
            elif opsd_cfg.get('enabled', False):
                _opsd_backup = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                try:
                    with open(P2_JSONL, encoding='utf-8') as _f:
                        _opsd_src = [json.loads(_ln) for _ln in _f if _ln.strip()]
                    with open(VAL_JSONL, encoding='utf-8') as _f:
                        _opsd_val = [json.loads(_ln) for _ln in _f if _ln.strip()]
                    _tag_id2 = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
                    _stop2 = list({t for t in [tokenizer.eos_token_id, _tag_id2] if t is not None and t >= 0})
                    # 錨の一般文 = Phase 1 のうち Phase 2（介護の仕上げ）に無い行（ベンチ・FLORES はデータ準備で除外済み）
                    _anc_rows = []
                    if (opsd_cfg.get('anchor') or {}).get('enabled', False) and os.path.isfile(P1_JSONL):
                        _p2k = {(r.get('src_lang'), r.get('tgt_lang'), (r.get('source') or '').strip()) for r in _opsd_src}
                        with open(P1_JSONL, encoding='utf-8') as _f:
                            for _ln in _f:
                                if _ln.strip():
                                    _r = json.loads(_ln)
                                    if (_r.get('src_lang'), _r.get('tgt_lang'), (_r.get('source') or '').strip()) not in _p2k \
                                            and not _r.get('glossary'):
                                        _anc_rows.append(_r)
                    _anc_ad = os.path.join(work_dir, (opsd_cfg.get('anchor') or {}).get('teacher_adapter', 'adapter_production_current'))
                    _focus_rows, _plan = [], (_read_json_safe(os.path.join(work_dir, DISTILL_FOCUS_FILE)) if cpo_only else {}) or {}
                    if _plan:  # 強化ラウンド: 前回の判定から立てた重点（錨の量・弱い方向・落ちた分野）を反映
                        opsd_cfg = dict(opsd_cfg, anchor=dict(opsd_cfg.get('anchor') or {}, n_sources=int(_plan.get('anchor_n', 400))))
                        if _plan.get('anchor_dirs'):
                            _ad = set(_plan['anchor_dirs'])
                            _anc_w = [r for r in _anc_rows if f"{r.get('src_lang')}->{r.get('tgt_lang')}" in _ad]
                            _anc_rows = _anc_w + [r for r in _anc_rows if f"{r.get('src_lang')}->{r.get('tgt_lang')}" not in _ad][:len(_anc_w) // 2]
                        _focus_rows = _focus_rows_for_domains(_opsd_src + [r for r in _anc_rows], cfg, _plan.get('focus_domains') or [])
                        print(f"🧭 [強化ラウンド] 重点: 錨 {_plan.get('anchor_n')} 文（弱い方向 {_plan.get('anchor_dirs')}）"
                              f"・分野 {_plan.get('focus_domains')} → 学習データから {len(_focus_rows)} 文")
                    _opsd_base = float((_ck_state.get('partial') or {}).get('base_loss')) if (_ck_state.get('partial') or {}).get('tag') == 'opsd' \
                        else _eval_val_loss_for_cpo()
                    final_loss, _opsd_ok, _opsd_info = _run_phase3_opsd(
                        model, tokenizer, _opsd_src, opsd_cfg, int(tr_cfg['max_seq_len']), _eval_val_loss_for_cpo, _opsd_base,
                        use_bf16, has_cuda, _stop2, int(rt.get('inf_bs', 24)), _opsd_val, cfg=cfg,
                        prohib_num_eval_items=locals().get('_pn_eval_items') or [], anchor_rows=_anc_rows, anchor_adapter=_anc_ad,
                        focus_rows=_focus_rows, ckpt=_ck)
                    del _anc_rows
                    cpo_info['opsd'] = _opsd_info
                    del _opsd_src, _opsd_val
                    if _ck is not None:
                        _ck.save(model, ['cpo', 'opsd'], opsd=_opsd_info, final_loss=final_loss)
                except (torch.cuda.OutOfMemoryError, RuntimeError) as _opsd_e:
                    set_peft_model_state_dict(model, _opsd_backup)
                    cpo_info['opsd'] = {'status': 'error', 'reason': f'{type(_opsd_e).__name__}: {str(_opsd_e)[:160]}'}
                    print(f"⚠️ [Phase3:OPSD] 実行時エラーのため省略し、直前の重みに戻しました: {cpo_info['opsd']['reason']}")
                    if has_cuda:
                        torch.cuda.empty_cache()
                del _opsd_backup
            # [Drive v4 準拠] Phase 4 Annealing: 人手の実対訳（介護コアの一部）を低い学習率で 1 周して仕上げる。
            # 検証損失の悪化が上限以内なら採用、超えたら直前の重みに戻す（CPO だけのラウンドでは行わない）
            ann_cfg = tr_cfg.get('phase4_annealing') or {}
            _ann_fn = pipe.get('annealing_file', '')
            _ann_path = os.path.join(work_dir, _ann_fn) if _ann_fn else ''
            if ann_cfg.get('enabled', False) and (not cpo_only or ann_cfg.get('in_rounds', True)) and _ann_path and os.path.isfile(_ann_path):
                _ann_leak = leak_keys_for_annealing(work_dir, pipe)
                _ann_extra = _annealing_extra_rows(work_dir, ann_cfg, _ann_leak)
                _rec_cfg = ann_cfg.get('recover') or {}
                if cpo_only and _rec_cfg.get('enabled', False):
                    with open(P2_JSONL, encoding='utf-8') as _f:  # 介護の文だけ（ウェブや字幕から集めた opus_* は思い出させない）
                        _care = [r for r in (json.loads(_ln) for _ln in _f if _ln.strip()) if not str(r.get('domain') or '').startswith('opus')]
                    _ann_extra += _forgotten_rows(model, _care, os.path.join(work_dir, 'adapter_production_current'), tok_fn, collator,
                                                  _rec_cfg, use_bf16, has_cuda, _ann_leak)
                    del _care
                cpo_info['annealing'] = _run_phase4_annealing(
                    model, _ann_path, ann_cfg, tok_fn, collator, ds_val, _eval_val_loss_for_cpo, out_dir,
                    per_dev_bs, grad_accum, use_bf16, has_cuda, cpu_workers, ta_params,
                    leak_keys=_ann_leak, extra_rows=_ann_extra)
                if cpo_info['annealing'].get('adopted'):
                    final_loss = cpo_info['annealing']['post']
            del p2_backup_sd
            gc.collect()
            if has_cuda:
                torch.cuda.empty_cache()
            ev_dir = os.path.join(out_dir, 'ckpt_reboot_v1_p3_eval')
            if os.path.exists(ev_dir):
                shutil.rmtree(ev_dir, ignore_errors=True)
    else:
        print('ℹ️ [Phase3:CPO] 設定で無効 → スキップ（Phase 2 の結果を最終とします）')

    local_adapter = os.path.join(out_dir, pipe['output_adapter_name'])
    drive_adapter = os.path.join(work_dir, pipe['output_adapter_name'])
    if os.path.exists(local_adapter):
        shutil.rmtree(local_adapter)
    model.save_pretrained(local_adapter)
    tokenizer.save_pretrained(local_adapter)
    if os.path.exists(drive_adapter):
        shutil.rmtree(drive_adapter)
    shutil.copytree(local_adapter, drive_adapter)
    if _ck is not None:
        _ck.clear()  # 最後まで終わった → 途中保存は不要（ステージの保存で保管場所からも消す）

    state_file = os.path.join(work_dir, pipe['progress_file'])
    state = json.load(open(state_file, encoding='utf-8')) if os.path.exists(state_file) else {}
    sk = pipe['stage_key']
    state.setdefault('stage_eval_loss', {})[sk] = round(final_loss, 4)
    if not cpo_only:  # 強化ラウンドでは Phase 1/2 の記録を残す
        state[f'stage{sk}_pre_eval_loss'] = round(pre_p2, 4)
        state[f'stage{sk}_phase1_eval_loss'] = round(post_p1, 4)
        state[f'stage{sk}_phase2_eval_loss'] = round(post_p2, 4)
        state[f'stage{sk}_base_pre_eval_loss'] = round(pre_p1, 4)
    else:
        state[f'stage{sk}_cpo_round_ref_eval_loss'] = round(post_p2, 4)
    state[f'stage{sk}_phase3_cpo_eval_loss'] = round(final_loss, 4)
    state[f'stage{sk}_phase3_cpo_pref_acc'] = round(cpo_pref_acc, 4)
    state[f'stage{sk}_phase3_cpo_adopted'] = bool(cpo_adopted)
    state[f'stage{sk}_phase3_cpo_status'] = cpo_status
    state[f'stage{sk}_phase3_cpo_pairs_used'] = int(cpo_info.get('used', 0))
    state[f'stage{sk}_phase3_cpo_synthetic'] = cpo_info.get('synthetic', {})
    if cpo_info.get('opsd'):
        state[f'stage{sk}_phase3_opsd'] = cpo_info['opsd']
    if 'annealing' in cpo_info:
        state[f'stage{sk}_phase4_annealing'] = cpo_info['annealing']
    state[f'stage{sk}_drift'] = round(final_loss - pre_p2, 4)
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    del model, base_model
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()
    _prof.mark('アダプター保存・Drive同期')
    _prof.summary()
    print('👉 次にセル4を実行して、Dev 159問 Smart Auto-Loop（3層トリアージ＋候補GGUF生成）を行ってください。')
    return {'base_pre_loss': pre_p1, 'phase1_loss': post_p1, 'phase2_loss': post_p2, 'phase3_cpo_loss': final_loss,
            'phase3_cpo_pref_acc': cpo_pref_acc, 'phase3_cpo_adopted': cpo_adopted, 'phase3_cpo_status': cpo_status,
            'cpo_only': bool(cpo_only), 'cpo_pairs': int(cpo_info.get('used', 0)),
            'phase3_opsd_adopted': (cpo_info.get('opsd') or {}).get('status') == 'adopted', 'opsd': cpo_info.get('opsd'),
            'phase4_annealing_adopted': bool((cpo_info.get('annealing') or {}).get('adopted'))}


def run_smart_loop_and_triage(
    work_dir: str = DEFAULT_WORK_DIR,
    out_dir: str = DEFAULT_OUT_DIR,
):
    """セル4：Smart Auto-Loop Engineering（3層トリアージ・LoRA文脈課題のみ限定補習・4倍リプレイ・ローカルGGUF生成）。"""
    _install_plamo_kv_fix()
    import collections, gc, inspect, json, os, random, re, shutil, subprocess, time, torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, EarlyStoppingCallback
    from peft import PeftModel

    _prof = _PhaseProfiler('Cell4:SmartLoop')
    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    tr_cfg = cfg['training']
    loop_cfg = cfg['autoloop']

    MODEL_ID = pipe['model_id']
    ADAPTER_NAME = pipe['output_adapter_name']
    ADAPTER_DIR = os.path.join(work_dir, ADAPTER_NAME)
    BEST_ADAPTER_DIR = os.path.join(out_dir, f'best_{ADAPTER_NAME}')
    TRAIN_P1_JSONL = os.path.join(out_dir, pipe['train_phase1_jsonl'])
    VAL_OUT = os.path.join(out_dir, pipe['val_jsonl_name'])
    FIX_BANK_NAMES = pipe.get('fix_bank_files') or [pipe['fix_bank_file']]
    FIX_BANK_PATHS = [os.path.join(work_dir, fn) for fn in FIX_BANK_NAMES if os.path.exists(os.path.join(work_dir, fn))]
    DOM_BANK_ALIASES = loop_cfg.get('domain_bank_aliases', {})
    MAX_TGT_PER_DOM = int(loop_cfg.get('max_targeted_per_domain', 80))
    REG_DIR_BOOST = float(loop_cfg.get('regression_dir_boost', 1.5))
    OUT_GGUF = os.path.join(out_dir, pipe['stage_gguf_name'])
    STAGE_GGUF = os.path.join(work_dir, pipe['stage_gguf_name'])
    STATE_FILE = os.path.join(work_dir, pipe['progress_file'])
    LOOP_REPORT_FILE = os.path.join(work_dir, pipe['loop_report_file'])

    MAX_AUTO_LOOPS = int(loop_cfg['max_auto_loops'])
    PATCH_ONLY_LORA_CTX = bool(loop_cfg.get('patch_only_lora_context', True))
    GLOSS_DOMS = set(loop_cfg['glossary_fixable_domains'])
    BASE_LOOP_LR = float(loop_cfg['base_lr'])
    MIN_LOOP_LR = float(loop_cfg['min_lr'])
    MAX_LOOP_LR = float(loop_cfg['max_lr'])
    LR_DECAY = float(loop_cfg['lr_decay'])
    LR_BACKOFF = float(loop_cfg['lr_backoff_factor'])
    LR_BOOST = float(loop_cfg['lr_boost_factor'])
    UNDERFIT_DRIFT_TH = float(loop_cfg['underfit_drift_threshold'])
    MAX_CONSEC_REJECTS = int(loop_cfg['max_consecutive_rejects'])
    MAX_DOM_WEIGHT = int(loop_cfg['max_domain_weight'])
    BASE_REPLAY_MULT = float(loop_cfg['base_replay_multiplier'])
    FORM_ERR_DOM_MAP = loop_cfg['form_error_domain_map']
    MAX_DRIFT_ALLOWED = float(loop_cfg['max_drift_allowed'])
    DROPOUT_VAL = float(tr_cfg['phase2']['dropout'])
    MAX_SEQ_LEN = int(tr_cfg['max_seq_len'])

    rt = _configure_runtime_resources(torch)
    has_cuda, use_bf16, cpu_workers = rt['has_cuda'], rt['use_bf16'], rt['cpu_workers']
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    TAG_ID = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
    STOP_IDS = list({tid for tid in [tokenizer.eos_token_id, TAG_ID] if tid is not None and tid >= 0})

    def load_adapter_model(adapter_path: str, trainable: bool = False):
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'), trust_remote_code=True,
        )
        base.config.use_cache = False
        m = PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)
        if trainable:
            for mod in m.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = DROPOUT_VAL
        else:
            if hasattr(m, 'activation_checkpointing_disable'):
                m.activation_checkpointing_disable()
            elif hasattr(m, 'gradient_checkpointing_disable'):
                m.gradient_checkpointing_disable()
            m.eval()
        return m

    init_adapter_dir = _stage_adapter_from_drive(work_dir, out_dir, ADAPTER_NAME, local_prefix='loop_init_', force_sync=True)
    model = load_adapter_model(init_adapter_dir, trainable=False)
    _prof.mark('初期モデル・アダプターロード')

    with open(os.path.join(work_dir, pipe['eval_benchmark_file']), encoding='utf-8') as f:
        eval_cfg = json.load(f)
    std_tests = [tuple(x) for x in eval_cfg['std_tests']]
    unseen_tests = [tuple(x) for x in eval_cfg['unseen_tests']]
    all_tests = std_tests + unseen_tests
    NG_STRICT = tuple(cfg['data_prep']['ng_ne_strict'])
    AUDIT_INV = cfg['audit_inversion_rules']
    SEM_RULES = cfg['semantic_weakness_rules']

    # Build absolute 2,000-item + VAL zero-leak blocklist for patch rounds
    leak_block = {(sl, tl, s.strip()) for sl, tl, s in all_tests}
    bench2000_path = os.path.join(work_dir, pipe['stat_eval_benchmark_file'])
    if os.path.exists(bench2000_path):
        with open(bench2000_path, encoding='utf-8') as f:
            for it in json.load(f)['items']:
                leak_block.add((it['sl'], it['tl'], it['src'].strip()))

    assert os.path.exists(VAL_OUT), f'❌ {VAL_OUT} が見つかりません（先にセル2を実行）'
    assert os.path.exists(TRAIN_P1_JSONL), f'❌ {TRAIN_P1_JSONL} が見つかりません（先にセル2を実行）'
    assert len(FIX_BANK_PATHS) > 0, f'❌ 補習バンクが見つかりません: {FIX_BANK_NAMES}'

    val_rows_raw = [json.loads(l) for l in open(VAL_OUT, encoding='utf-8') if l.strip()]
    val_key_set = (
        {(r['src_lang'], r['tgt_lang'], r['source'].strip()) for r in val_rows_raw}
        | {(r['tgt_lang'], r['src_lang'], r['target'].strip()) for r in val_rows_raw}
    )

    tok_fn = _make_tokenize_fn(tokenizer, MAX_SEQ_LEN)
    collator = _make_pad_collator(tokenizer)
    raw_val = load_dataset('json', data_files=VAL_OUT, split='train')
    ds_val = raw_val.map(lambda r: tok_fn(r, is_train=False), remove_columns=raw_val.column_names)
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    _prof.mark('検証セットトークナイズ')

    pad_cache = {'checked': False, 'zero_pad': False, 'use_cache': False}
    eval_bs = max(int(loop_cfg['eval_batch_size_bf16'] if use_bf16 else loop_cfg['eval_batch_size_fp32']), rt['inf_bs'])

    # [ColabMagi fix 2026-12-18] Smart Loop の検証 loss 評価は OOM 時の縮小が無く、A100-40GB で
    # bs=192 × 384tok × 語彙85k のロジット(fp32 で 23GiB)を確保して落ちた。上限 48 から始め、OOM なら半減して続ける
    loop_eval_bs = [max(1, min(int(rt['eval_bs']), 48))]

    def eval_val_loss(cur_model):
        while True:
            try:
                return _eval_val_loss_once(cur_model, loop_eval_bs[0])
            except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_e:
                if 'out of memory' not in str(oom_e).lower() or loop_eval_bs[0] <= 1:
                    raise
                gc.collect()
                if has_cuda:
                    torch.cuda.empty_cache()
                loop_eval_bs[0] = max(1, loop_eval_bs[0] // 2)
                print(f'⚠️ [Loop] 検証 loss 評価で OOM → 評価バッチを {loop_eval_bs[0]} に縮小して再試行')

    def _eval_val_loss_once(cur_model, ev_bs):
        kw = dict(
            output_dir=os.path.join(out_dir, 'tmp_reboot_eval'),
            per_device_eval_batch_size=ev_bs,
            eval_accumulation_steps=4,
            prediction_loss_only=True,
            dataloader_num_workers=cpu_workers,
            dataloader_pin_memory=has_cuda,
            dataloader_persistent_workers=(cpu_workers > 0),
            dataloader_prefetch_factor=4,
            bf16=use_bf16, fp16=False, tf32=use_bf16, disable_tqdm=True, report_to='none', remove_unused_columns=False,
        )
        kw = {k: v for k, v in kw.items() if k in ta_params}
        t = Trainer(model=cur_model, args=TrainingArguments(**kw), eval_dataset=ds_val, data_collator=collator)
        vl = float(t.evaluate()['eval_loss'])
        del t
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        return vl

    def run_full_audit(cur_model, pre_loss: float):
        if hasattr(cur_model, 'activation_checkpointing_disable'):
            cur_model.activation_checkpointing_disable()
        elif hasattr(cur_model, 'gradient_checkpointing_disable'):
            cur_model.gradient_checkpointing_disable()
        cur_model.eval()
        prompts = [_build_pfml3_prefix({'src_lang': sl, 'tgt_lang': tl, 'source': src}) for (sl, tl, src) in all_tests]
        t_inf = time.perf_counter()
        gens = _translate_batched_safe(cur_model, tokenizer, prompts, STOP_IDS, init_bs=eval_bs, max_new_toks=int(loop_cfg.get('max_new_tokens', 192)), pad_cache=pad_cache, label='Dev159')
        inf_sec = max(1e-6, time.perf_counter() - t_inf)
        _prof.mark(f'159問推論 ({len(all_tests)/inf_sec:.1f}問/秒)')

        ng_hits, inv_hits, sem_hits = [], [], []
        empty_hits = rep_hits = num_miss = special_tok_hits = copy_or_script_hits = len_anom_hits = 0
        lines = []
        for i, ((sl, tl, src), gen) in enumerate(zip(all_tests, gens), 1):
            tag = f'STD-{i:02d}' if i <= len(std_tests) else f'UNSEEN-{i:02d}'
            lines.append(f'[{tag}] ({sl}->{tl}) {src} => {gen}')
            if not gen:
                empty_hits += 1
            if tl == 'ne':
                for ng in NG_STRICT:
                    if ng in gen:
                        ng_hits.append((i, ng, gen))
            for ir in AUDIT_INV:
                if _rule_matches(ir, sl, tl, src, gen):
                    inv_hits.append((i, ir['reason'], gen))
            if re.search(r'[0-9]', src) and not re.search(r'[0-9०-९]', gen):
                num_miss += 1
            if (
                re.search(r'(.{4,20})\1{2,}', gen)
                or re.search(r'(\S{1,12})(?:\s+\1){3,}', gen)
                or re.search(r'(?<!\S)(\S{2,})(?:\s+\1){2,}(?!\S)', gen)
            ):
                rep_hits += 1
            if '<|plamo:' in gen:
                special_tok_hits += 1
            if (
                gen == src
                or (tl == 'ne' and re.search(r'[ぁ-んァ-ヶ一-龥]', gen))
                or (tl == 'vi' and re.search(r'[ぁ-んァ-ヶ一-龥\u0900-\u097F]', gen))
                or (tl == 'ja' and re.search(r'[\u0900-\u097F]', gen))
            ):
                copy_or_script_hits += 1
            min_ratio = 0.15 if tl == 'ja' else 0.25
            if gen and (len(gen) < max(2, int(len(src) * min_ratio)) or len(gen) > max(120, int(len(src) * 4.5))):
                len_anom_hits += 1
            for sr in SEM_RULES:
                if _rule_matches(sr, sl, tl, src, gen):
                    sem_hits.append((i, sr['domain'], sr['reason'], src, gen))

        val_loss = eval_val_loss(cur_model)
        _prof.mark('隔離検証eval_loss計算')
        drift = val_loss - pre_loss
        form_fail = len(ng_hits) + len(inv_hits) + empty_hits + rep_hits + num_miss + special_tok_hits + copy_or_script_hits + max(0, len_anom_hits - 1)
        lora_ctx_fail = sum(1 for h in sem_hits if h[1] not in GLOSS_DOMS)
        return {
            'passed': (form_fail == 0 and drift <= MAX_DRIFT_ALLOWED),
            'form_fail': form_fail,
            'sem_fail': len(sem_hits),
            'lora_ctx_fail': lora_ctx_fail,
            'val_loss': round(val_loss, 4),
            'drift': round(drift, 4),
            'ng_hits': ng_hits,
            'inv_hits': inv_hits,
            'empty_hits': empty_hits,
            'rep_hits': rep_hits,
            'num_miss': num_miss,
            'special_tok_hits': special_tok_hits,
            'copy_or_script_hits': copy_or_script_hits,
            'len_anom_hits': len_anom_hits,
            'sem_hits': sem_hits,
            'lines': lines,
        }

    def _is_safe_patch_row(r: dict) -> bool:
        sl, tl, s, t = r['src_lang'], r['tgt_lang'], r['source'].strip(), r['target'].strip()
        if (sl, tl, s) in leak_block or (tl, sl, t) in leak_block:
            return False
        if (sl, tl, s) in val_key_set or (tl, sl, t) in val_key_set:
            return False
        if _is_holdout_key(sl, tl, s) or _is_holdout_key(tl, sl, t):
            return False
        return True

    cached_fix, cached_base_by_dir = None, None
    def build_patch_jsonl(dom_weights: dict, r_idx: int, replay_mult: float, regressed_dirs=None):
        nonlocal cached_fix, cached_base_by_dir
        if cached_fix is None:
            cached_fix = []
            seen_fix = set()
            for bp in FIX_BANK_PATHS:
                for l in open(bp, encoding='utf-8'):
                    if not l.strip():
                        continue
                    r = json.loads(l)
                    fk = (r['src_lang'], r['tgt_lang'], r['source'].strip())
                    if fk not in seen_fix:
                        seen_fix.add(fk)
                        cached_fix.append(r)
        if cached_base_by_dir is None:
            cached_base_by_dir = collections.defaultdict(list)
            for l in open(TRAIN_P1_JSONL, encoding='utf-8'):
                if not l.strip():
                    continue
                r = json.loads(l)
                if _is_safe_patch_row(r) and _trusted_target(r):  # 復習に字幕の切れ端やウェブの粗い訳を混ぜない
                    cached_base_by_dir[(r['src_lang'], r['tgt_lang'])].append(r)

        rng = random.Random(int(loop_cfg['patch_seed_base']) + r_idx)
        # Expand weakness domains through configured aliases across all fix banks
        alias_weight = {}
        for dom, w in dom_weights.items():
            for bank_dom in DOM_BANK_ALIASES.get(dom, [dom]):
                alias_weight[bank_dom] = max(alias_weight.get(bank_dom, 0), int(w))

        by_dom_rows = collections.defaultdict(list)
        for r in cached_fix:
            bdom = r.get('domain')
            if alias_weight.get(bdom, 0) > 0 and _is_safe_patch_row(r):
                by_dom_rows[bdom].append(r)

        targeted, tgt_keys = [], set()
        for bdom, rows in by_dom_rows.items():
            rng.shuffle(rows)
            w = min(MAX_DOM_WEIGHT, alias_weight[bdom])
            cap = max(1, MAX_TGT_PER_DOM // max(1, w))
            for r in rows[:cap]:
                tgt_keys.add((r['src_lang'], r['tgt_lang'], r['source'].strip()))
                for _ in range(w):
                    targeted.append(r)
        if not targeted:
            return None, 0, 0

        # Stratified 4-direction replay with regression-direction boost
        total_avail = sum(len(v) for v in cached_base_by_dir.values())
        rep_n = min(total_avail, max(200, min(1200, int(len(targeted) * replay_mult))))
        reg_set = set(regressed_dirs or [])
        all_dirs = sorted(cached_base_by_dir.keys())
        dir_weights = {d: (REG_DIR_BOOST if d in reg_set else 1.0) for d in all_dirs}
        w_sum = sum(dir_weights.values()) or 1.0
        replay = []
        for d in all_dirs:
            quota = max(1, int(round(rep_n * dir_weights[d] / w_sum)))
            pool = list(cached_base_by_dir[d])
            rng.shuffle(pool)
            picked = 0
            for r in pool:
                if picked >= quota:
                    break
                k = (r['src_lang'], r['tgt_lang'], r['source'].strip())
                if k not in tgt_keys:
                    replay.append(r)
                    picked += 1
        merged = targeted + replay
        rng.shuffle(merged)
        out_p = os.path.join(out_dir, f'reboot_v1_loop_r{r_idx}.jsonl')
        with open(out_p, 'w', encoding='utf-8') as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        return out_p, len(targeted), len(replay)

    def _collect_patch_domains(audit_obj: dict):
        doms = collections.Counter()
        for h in audit_obj['sem_hits']:
            if PATCH_ONLY_LORA_CTX and h[1] in GLOSS_DOMS:
                continue
            doms[h[1]] += 1
        if audit_obj['ng_hits']:
            for d in FORM_ERR_DOM_MAP.get('ng_strict', []):
                doms[d] += len(audit_obj['ng_hits'])
        for _, reason, _ in audit_obj['inv_hits']:
            for d in FORM_ERR_DOM_MAP.get(reason, []):
                doms[d] += 1
        return doms

    st_now = json.load(open(STATE_FILE, encoding='utf-8')) if os.path.exists(STATE_FILE) else {}
    sk = pipe['stage_key']
    base_val_loss = None  # Anchored dynamically to Round 1's actual val_loss for exact drift tracking

    loop_history = []
    best_score, best_audit, best_round = None, None, 1
    best_fail_keys = set()
    prev_doms = collections.Counter()
    regressed_dirs = set()
    tried_configs = set()
    cur_lr, cur_replay_mult, cur_epochs = BASE_LOOP_LR, BASE_REPLAY_MULT, 1
    consecutive_rejects = 0
    last_decision = 'init' 
    soup_alphas = [float(a) for a in loop_cfg.get('model_soup_alphas', [1.0, 0.65, 0.35, 0.20, 0.0])]
    MIN_PLATEAU_GAIN = float(loop_cfg.get('min_val_loss_gain_plateau', 0.0015))
    enable_targeted_cpo = bool(loop_cfg.get('enable_targeted_cpo_round', True))
    used_cpo_rounds = 0
    seen_fail_signatures = set()
    all_cpo_pairs, _ = _load_cpo_pairs(work_dir, pipe) if enable_targeted_cpo else ([], {})

    def _lora_l2_norm(cur_model) -> float:
        from peft import get_peft_model_state_dict as _get_sd
        sd = _get_sd(cur_model)
        sq = sum(float(v.detach().float().pow(2).sum().item()) for v in sd.values())
        return round(sq ** 0.5, 3)

    def _select_best_soup_alpha(cur_model, pre_sd: dict, cand_sd: dict, alphas):
        """Model Soup (線形重み補間): α=0.0(無変更)を含めて比較し、有害な蒸留更新を即時検知・遮断。"""
        from peft import set_peft_model_state_dict as _set_sd
        max_diff = max((float((cand_sd[k].float() - pre_sd[k].float()).abs().max().item()) for k in cand_sd if k in pre_sd), default=0.0)
        if max_diff < 1e-7:
            print('   🧪 [Model Soup 探索] 重み差分なし（内部ロールバック済み）→ 探索スキップ')
            return 0.0, float(best_audit['val_loss'])
        cur_model.eval()
        best_a, best_vl, best_sd = 0.0, float('inf'), pre_sd
        probe_logs = []
        for a in alphas:
            if abs(a - 1.0) < 1e-6:
                interp_sd = cand_sd
            elif abs(a) < 1e-6:
                interp_sd = pre_sd
            else:
                interp_sd = {k: (pre_sd[k].float() * (1.0 - a) + cand_sd[k].float() * a).to(cand_sd[k].dtype) for k in cand_sd}
            _set_sd(cur_model, interp_sd)
            vl = eval_val_loss(cur_model)
            probe_logs.append(f'α={a:.2f}:{vl:.4f}')
            if vl < best_vl - 1e-6:
                best_vl, best_a, best_sd = vl, a, interp_sd
        _set_sd(cur_model, best_sd)
        if abs(best_a) < 1e-6:
            print(f"   🛡️ [Model Soup 蒸留劣化ガード] {' | '.join(probe_logs)} → α=0.00 が最良（更新が汎用分布を劣化させたため即時ロールバック）")
        else:
            print(f"   🧪 [Model Soup 探索] {' | '.join(probe_logs)} → 最適 α={best_a:.2f} (val_loss={best_vl:.4f}, LoRA_L2={_lora_l2_norm(cur_model):.2f})")
        return best_a, best_vl

    print(f'🧠 Smart Loop Engineering v2 開始（最大{MAX_AUTO_LOOPS}ラウンド・補習バンク{len(FIX_BANK_PATHS)}本・層化＆回帰保護リプレイ）')
    for r_idx in range(1, MAX_AUTO_LOOPS + 1):
        t_r = time.time()
        audit = run_full_audit(model, base_val_loss if base_val_loss is not None else 0.0)
        if base_val_loss is None:
            base_val_loss = audit['val_loss']
            audit['drift'] = 0.0
            audit['passed'] = (audit['form_fail'] == 0)
        patch_doms = _collect_patch_domains(audit)
        fail_keys = {(h[0], h[1], h[2]) for h in audit['sem_hits']}
        # Rank by (form_fail, lora_ctx_fail, sem_fail, val_loss)
        score = (audit['form_fail'], audit['lora_ctx_fail'], audit['sem_fail'], audit['val_loss'])
        resolved_n = len(best_fail_keys - fail_keys) if best_score is not None else 0
        regressed_n = len(fail_keys - best_fail_keys) if best_score is not None else 0
        prev_best_ctx = best_audit['lora_ctx_fail'] if best_audit is not None else audit['lora_ctx_fail']
        form_regressed = (best_audit is not None) and (audit['form_fail'] > best_audit['form_fail'])
        net_regressed = (best_audit is not None) and (regressed_n > resolved_n and audit['lora_ctx_fail'] >= best_audit['lora_ctx_fail'])
        improved = (best_score is None) or (
            score < best_score and audit['drift'] <= MAX_DRIFT_ALLOWED and not form_regressed and not net_regressed
        )

        loop_history.append({
            'round': r_idx, 'decision_in': last_decision, 'form_fail': audit['form_fail'],
            'lora_ctx_fail': audit['lora_ctx_fail'], 'sem_fail': audit['sem_fail'],
            'val_loss': audit['val_loss'], 'drift': audit['drift'], 'patch_domains': dict(patch_doms),
            'resolved_vs_best': resolved_n, 'regressed_vs_best': regressed_n,
            'accepted': improved, 'elapsed_sec': round(time.time() - t_r, 1),
        })
        print(
            f"🔁 [Round {r_idx}/{MAX_AUTO_LOOPS} | {last_decision}] form={audit['form_fail']} | lora_ctx={audit['lora_ctx_fail']} "
            f"| sem_all={audit['sem_fail']} (+{resolved_n}/-{regressed_n}) | val_loss={audit['val_loss']:.4f} (drift {audit['drift']:+.4f})"
        )

        fail_sig = frozenset(fail_keys)
        _true_aba = (len(seen_fail_signatures) >= 2 and fail_sig in seen_fail_signatures and fail_sig != frozenset(best_fail_keys))
        _stuck_after_cpo = (r_idx >= 3 and used_cpo_rounds >= 1 and fail_sig in seen_fail_signatures)
        oscillated = (not improved) and (_true_aba or _stuck_after_cpo)
        seen_fail_signatures.add(fail_sig)
        plateau_hit = False
        if improved and best_audit is not None:
            _err_dropped = (
                audit['form_fail'] < best_audit['form_fail']
                or audit['lora_ctx_fail'] < best_audit['lora_ctx_fail']
                or audit['sem_fail'] < best_audit['sem_fail']
            )
            _vl_gain = best_audit['val_loss'] - audit['val_loss']
            if (not _err_dropped) and (_vl_gain < MIN_PLATEAU_GAIN):
                plateau_hit = True

        if improved:
            ctx_drop = (prev_best_ctx - audit['lora_ctx_fail']) if best_score is not None else 0
            best_score, best_audit, best_round, best_fail_keys = score, audit, r_idx, fail_keys
            consecutive_rejects = 0
            regressed_dirs = set()
            if os.path.exists(BEST_ADAPTER_DIR):
                shutil.rmtree(BEST_ADAPTER_DIR)
            model.save_pretrained(BEST_ADAPTER_DIR)
            tokenizer.save_pretrained(BEST_ADAPTER_DIR)
            print(f'   ✅ ベストモデル更新 (Round {r_idx})')
            if r_idx >= 2 and ctx_drop <= 1 and audit['drift'] < UNDERFIT_DRIFT_TH:
                cur_lr = min(MAX_LOOP_LR, cur_lr * LR_BOOST)
                cur_epochs = 2
                last_decision = 'boost_underfit'
            else:
                if r_idx >= 2:
                    cur_lr = max(MIN_LOOP_LR, cur_lr * LR_DECAY)
                cur_epochs = 1
                last_decision = 'normal_refine'
            cur_replay_mult = BASE_REPLAY_MULT
        else:
            consecutive_rejects += 1
            # Identify which language directions regressed so retry replay protects them
            new_fails = fail_keys - best_fail_keys
            for idx_item, _, _ in new_fails:
                if 1 <= idx_item <= len(all_tests):
                    regressed_dirs.add((all_tests[idx_item - 1][0], all_tests[idx_item - 1][1]))
            if audit['drift'] > MAX_DRIFT_ALLOWED:
                rej_reason = '過学習ドリフト超過'
                cur_lr = max(MIN_LOOP_LR, cur_lr * LR_BACKOFF)
                cur_replay_mult = min(6.0, cur_replay_mult * 1.5)
                last_decision = 'backoff_overfit_drift'
            elif form_regressed or regressed_n > 0:
                rej_reason = f'回帰検知 (form={form_regressed}, -{regressed_n}件, 保護方向={sorted(regressed_dirs)})'
                cur_lr = max(MIN_LOOP_LR, cur_lr * 0.65)
                cur_replay_mult = min(6.0, cur_replay_mult * 1.35)
                last_decision = 'backoff_regression_guard'
            else:
                rej_reason = 'スコア未改善'
                cur_lr = max(MIN_LOOP_LR, cur_lr * LR_BACKOFF)
                cur_replay_mult = min(6.0, cur_replay_mult * 1.25)
                last_decision = 'backoff_retry'
            print(f'   ⏪ Round {r_idx} リジェクト [{rej_reason}] → ベスト (Round {best_round}) へ即ロールバック')
            del model
            gc.collect()
            if has_cuda:
                torch.cuda.empty_cache()
            model = load_adapter_model(BEST_ADAPTER_DIR, trainable=False)
            if consecutive_rejects >= MAX_CONSEC_REJECTS or r_idx == MAX_AUTO_LOOPS:
                print('   🛑 連続未改善上限または最大ラウンド到達 → 安全終了')
                break
            cur_epochs = 1

        if oscillated:
            print('   🛑 [空回り防止] 過去ラウンドと同一の失敗集合への振動（モグラ叩き）を検知 → 最良モデルで安全終了')
            break
        if plateau_hit:
            print(f'   🛑 [空回り防止] エラー件数変化なし＆val_loss改善<{MIN_PLATEAU_GAIN:.4f}（収束プラトー）→ 過学習防止のため安全終了')
            break
        if best_audit['form_fail'] == 0 and best_audit['lora_ctx_fail'] == 0 and best_audit['drift'] <= MAX_DRIFT_ALLOWED:
            print('   🎯 形式エラー＆LoRA文脈課題ともに 0件達成！ループを正常終了します。')
            break
        _sat_ctx = int(loop_cfg.get('saturation_lora_ctx_max', 1))
        if best_audit['form_fail'] == 0 and best_audit['lora_ctx_fail'] <= _sat_ctx and best_audit['drift'] <= MAX_DRIFT_ALLOWED:
            # [ColabMagi 2026-12-18] 飽和停止: 残り1問のためのモグラ叩き・過学習を避ける
            print(f"   🎯 [飽和停止] form=0・LoRA文脈={best_audit['lora_ctx_fail']}件（≤{_sat_ctx}）→ 追加ラウンドを省略して終了")
            break
        if r_idx == MAX_AUTO_LOOPS:
            print('   ⏹️ 最大ループ回数到達 → 最良モデルを採用します。')
            break

        active_doms = _collect_patch_domains(best_audit)
        if not active_doms:
            print('   ℹ️ LoRA補習対象ドメインなし（残余はGlossary層で対応可能）→ ループ終了')
            break
        dom_weights = {}
        for dom, cnt in active_doms.items():
            w = 1 + (1 if cnt >= 2 else 0) + (1 if prev_doms.get(dom, 0) > 0 and cnt >= prev_doms[dom] else 0)
            dom_weights[dom] = min(MAX_DOM_WEIGHT, w)
        prev_doms = active_doms

        next_r = r_idx + 1
        # --- 深い自己診断と戦略自動切替 (Reflexive Multi-Strategy Planner) ---
        _fail_idx_set = set()
        for _h in best_audit.get('sem_hits', []):
            if isinstance(_h, (list, tuple)) and len(_h) >= 1 and isinstance(_h[0], int):
                _fail_idx_set.add(_h[0])
        for _hk in ('ng_hits', 'inv_hits'):
            for _h in best_audit.get(_hk, []):
                if isinstance(_h, (list, tuple)) and len(_h) >= 1 and isinstance(_h[0], int):
                    _fail_idx_set.add(_h[0])
        fail_dirs = sorted({
            f"{all_tests[_i - 1][0]}->{all_tests[_i - 1][1]}"
            for _i in _fail_idx_set if 1 <= _i <= len(all_tests)
        })
        if not fail_dirs:
            fail_dirs = ['ja->ne', 'ja->vi']
        use_cpo_now = (
            enable_targeted_cpo
            and len(all_cpo_pairs) >= 16
            and used_cpo_rounds < 2
            and (
                (not improved)
                or (r_idx >= 2 and (best_audit['form_fail'] > 0 or best_audit['lora_ctx_fail'] > 0) and used_cpo_rounds == 0)
            )
        )
        strategy_name = 'targeted_cpo' if use_cpo_now else 'adaptive_sft'
        cfg_sig = (strategy_name, tuple(sorted(dom_weights.items())), round(cur_lr, 8), cur_epochs, round(cur_replay_mult, 2), used_cpo_rounds)
        if cfg_sig in tried_configs:
            print('   🛑 同一戦略・補習条件の再実行を検知 → 無駄な再学習を避けて終了')
            break
        tried_configs.add(cfg_sig)
        if use_cpo_now:
            used_cpo_rounds += 1
            print(f"   🧠 [思考・診断 Round {next_r}] SFT膠着/誤訳癖残存(form={best_audit['form_fail']}, ctx={best_audit['lora_ctx_fail']}, 対象方向={fail_dirs}) → ゼロリーク Targeted CPO + Model Soup へ戦略切替")
        else:
            print(f"   🧠 [思考・診断 Round {next_r}] 失敗ドメイン重点補習(重み={dom_weights}, 退行保護={sorted(regressed_dirs) if regressed_dirs else 'なし'}) → Adaptive SFT + Model Soup を実行")

        del model
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        model = load_adapter_model(BEST_ADAPTER_DIR, trainable=True)
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        pre_loop_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

        if strategy_name == 'targeted_cpo':
            # 失敗方向を2倍重みづけ・全方向保護でゼロリークCPOペアを編成
            sel_cpo = []
            for p_it in all_cpo_pairs:
                d_it = f"{p_it['src_lang']}->{p_it['tgt_lang']}"
                sel_cpo.append(p_it)
                if d_it in fail_dirs:
                    sel_cpo.append(p_it)
            cpo_r_cfg = dict(tr_cfg.get('phase3_cpo', {}))
            cpo_r_cfg['num_train_epochs'] = int(loop_cfg.get('targeted_cpo_epochs', 1))
            cpo_r_cfg['learning_rate'] = float(loop_cfg.get('targeted_cpo_lr', 5e-6)) * (0.7 ** (used_cpo_rounds - 1))
            cpo_r_cfg['beta'] = float(loop_cfg.get('targeted_cpo_beta', 1.5))
            cpo_r_cfg['seed'] = int(cpo_r_cfg.get('seed', 2026121803)) + next_r * 17
            print(f"   🎯 [Targeted-CPO Round {next_r}] ゼロリーク選好ペア={len(sel_cpo)}件 | lr={cpo_r_cfg['learning_rate']:.2e} | beta={cpo_r_cfg['beta']}")
            _run_phase3_cpo(
                model=model, tokenizer=tokenizer, cpo_rows=sel_cpo,
                cpo_cfg=cpo_r_cfg, max_seq_len=int(tr_cfg['max_seq_len']),
                eval_fn=lambda: eval_val_loss(model), post_p2_loss=float(best_audit['val_loss']),
                use_bf16=use_bf16, has_cuda=has_cuda, prof=_prof, require_improvement=True,
            )
            _prof.mark(f'Targeted-CPO Round {next_r} 実行')
        else:
            patch_jsonl, n_tgt, n_rep = build_patch_jsonl(dom_weights, next_r, cur_replay_mult, regressed_dirs=regressed_dirs)
            if not patch_jsonl:
                print('   ℹ️ 補習バンク該当データなし → ループ終了')
                del pre_loop_sd
                break
            print(f'   🛠️ [Smart-Patch Round {next_r} | {last_decision}] 重み={dom_weights} | 補習={n_tgt} + リプレイ={n_rep} | ep={cur_epochs} | lr={cur_lr:.2e}')
            _kim_p = bool(rt.get('keep_in_memory', False))
            raw_patch = load_dataset('json', data_files=patch_jsonl, split='train', keep_in_memory=_kim_p)
            ds_patch = raw_patch.map(tok_fn, fn_kwargs={'is_train': True}, remove_columns=raw_patch.column_names, num_proc=min(4, cpu_workers), keep_in_memory=_kim_p)

            r_ckpt_dir = os.path.join(out_dir, f'ckpt_reboot_v1_r{next_r}')
            if os.path.exists(r_ckpt_dir):
                shutil.rmtree(r_ckpt_dir)
            cur_bs = rt['train_bs']
            cur_accum = rt['grad_accum']
            for attempt in range(3):
                total_steps = max(1, ((len(ds_patch) + cur_bs * cur_accum - 1) // (cur_bs * cur_accum)) * cur_epochs)
                eval_iv = max(1, min(15, max(1, total_steps // 3)))
                kw_l = dict(
                    output_dir=os.path.join(out_dir, f'ckpt_reboot_v1_r{next_r}'),
                    num_train_epochs=cur_epochs, per_device_train_batch_size=cur_bs,
                    per_device_eval_batch_size=loop_eval_bs[0], eval_accumulation_steps=4, prediction_loss_only=True,
                    gradient_accumulation_steps=cur_accum, dataloader_num_workers=cpu_workers, dataloader_pin_memory=has_cuda, dataloader_persistent_workers=(cpu_workers > 0), dataloader_prefetch_factor=4,
                    learning_rate=cur_lr, lr_scheduler_type='cosine', warmup_ratio=0.1,
                    weight_decay=tr_cfg['phase2']['weight_decay'],
                    max_grad_norm=tr_cfg['phase2']['max_grad_norm'], fp16=False, bf16=use_bf16, tf32=use_bf16,
                    optim='adamw_torch_fused' if has_cuda else 'adamw_torch', group_by_length=True,
                    logging_steps=5, eval_strategy='steps', eval_steps=eval_iv, save_strategy='steps',
                    save_steps=eval_iv, save_total_limit=1, load_best_model_at_end=True,
                    metric_for_best_model='eval_loss', greater_is_better=False,
                    disable_tqdm=True, report_to='none', remove_unused_columns=False,
                )
                if 'eval_strategy' not in ta_params and 'evaluation_strategy' in ta_params:
                    kw_l['evaluation_strategy'] = kw_l.pop('eval_strategy')
                kw_l = {k: v for k, v in kw_l.items() if k in ta_params}
                loop_tr = Trainer(
                    model=model, args=TrainingArguments(**kw_l), train_dataset=ds_patch,
                    eval_dataset=ds_val, data_collator=collator,
                    callbacks=[EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.0005)],
                )
                try:
                    loop_tr.train()
                    _prof.mark(f'Smart-Patch Round {next_r} 再学習')
                    break
                except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_e:
                    if 'out of memory' not in str(oom_e).lower() or attempt == 2 or cur_bs <= 2:
                        del pre_loop_sd
                        raise
                    set_peft_model_state_dict(model, pre_loop_sd)
                    cur_bs = max(2, cur_bs // 2)
                    cur_accum *= 2
                    loop_eval_bs[0] = max(1, loop_eval_bs[0] // 2)  # [ColabMagi fix] 評価側の OOM もここで縮める
                finally:
                    del loop_tr
                    gc.collect()
                    if has_cuda:
                        torch.cuda.empty_cache()

        # --- Model Soup (線形重み補間) で val_loss 最良のスイートスポットを自動探索 ---
        cand_loop_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        _soup_a, _ = _select_best_soup_alpha(model, pre_loop_sd, cand_loop_sd, soup_alphas)
        del pre_loop_sd, cand_loop_sd
        if abs(_soup_a) < 1e-6:
            # [ColabMagi 2026-12-18] α=0.00 ＝ ベストと同じ重みに戻った → 同じ重みを再推論して「振動」と誤判定する前に終了
            consecutive_rejects += 1
            loop_history.append({
                'round': next_r, 'decision_in': strategy_name, 'skipped_eval': True,
                'form_fail': best_audit['form_fail'], 'lora_ctx_fail': best_audit['lora_ctx_fail'],
                'sem_fail': best_audit['sem_fail'], 'val_loss': best_audit['val_loss'],
                'drift': best_audit['drift'], 'accepted': False, 'reason': 'soup_alpha_zero',
            })
            print('   🛑 Model Soup が α=0.00（更新なし）を選択 → ベストのまま終了（同じ重みの再監査を省略）')
            break

    del model
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    # [ColabMagi 2026-12-22] 追加学習を効かせる強さの調整: 学習の採否は介護文の検証損失だけで決めていて、一般文の低下が見えない。
    # 開発用の問題（学習にも判定にも使わない）で強さごとに訳し、介護文を落とさずに一般文が戻る強さを重みに焼き込んでから判定へ進む
    # 強化ラウンドでは行わない（in_rounds: false）: 出発点の強さは決まっていて、学習のあとにまた下げると取り戻した現場の言い方が落ちるため
    strength_info = None
    _ls_cfg = tr_cfg.get('lora_strength') or {}
    _ls_round = int((_read_json_safe(os.path.join(work_dir, 'distill_rounds.json')) or {}).get('rounds') or 0)
    if _ls_cfg.get('enabled', False) and (_ls_round == 0 or _ls_cfg.get('in_rounds', True)):
        try:
            import importlib, sys
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in sys.path:
                sys.path.insert(0, _here)
            model = load_adapter_model(BEST_ADAPTER_DIR, trainable=False)
            strength_info = importlib.import_module('lora_strength').calibrate(
                sys.modules[__name__], model, tokenizer, STOP_IDS, BEST_ADAPTER_DIR, work_dir, out_dir, cfg, init_bs=eval_bs)
            del model
        except Exception as _lse:  # 強さの調整ができなくても、学習したままの重みで判定へ進む
            strength_info = {'strength': 1.0, 'status': f'error: {type(_lse).__name__}: {str(_lse)[:200]}'}
            print(f'⚠️ [強さの調整] 省略します（学習したままの強さで進みます）: {type(_lse).__name__}: {str(_lse)[:200]}')
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        _prof.mark('追加学習の強さの調整')

    # Only sync back to DriveFS if weights actually improved in Round > 1 (avoids DriveFS lag!)
    if best_round > 1 or (strength_info or {}).get('strength', 1.0) != 1.0:
        if os.path.exists(ADAPTER_DIR):
            shutil.rmtree(ADAPTER_DIR)
        shutil.copytree(BEST_ADAPTER_DIR, ADAPTER_DIR)
        _prof.mark('ベストアダプターDrive更新')
        print(f'💾 改善アダプターをDriveへ確定保存 (Round {best_round}): {ADAPTER_DIR}')
    else:
        print(f'💾 Round 1 が最良のため既存Driveアダプターを維持（不要なDriveFS書込スキップ）')

    # Convert directly from fast local SSD BEST_ADAPTER_DIR!
    llama_cpp_dir = os.path.join(out_dir, 'llama.cpp')
    if not os.path.exists(llama_cpp_dir):
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp', llama_cpp_dir], check=True)
    from huggingface_hub import snapshot_download
    base_cfg_dir = os.path.join(out_dir, 'plamo3_base_cfg')
    snapshot_download(MODEL_ID, local_dir=base_cfg_dir, allow_patterns=['*.json', '*.txt', '*.model'])
    gguf_env = os.environ.copy()
    gguf_env['PYTHONPATH'] = os.path.join(llama_cpp_dir, 'gguf-py') + os.pathsep + gguf_env.get('PYTHONPATH', '')
    subprocess.run([
        'python3', os.path.join(llama_cpp_dir, 'convert_lora_to_gguf.py'),
        BEST_ADAPTER_DIR, '--base', base_cfg_dir, '--outtype', 'f16', '--outfile', OUT_GGUF,
    ], check=True, env=gguf_env)

    with open(OUT_GGUF, 'rb') as f:
        magic = f.read(4)
    size_mb = os.path.getsize(OUT_GGUF) / (1024 * 1024)
    assert magic == b'GGUF', f'GGUFヘッダー不正: {magic}'
    assert size_mb < 256, f'サイズ超過: {size_mb:.1f} MB'
    shutil.copy2(OUT_GGUF, STAGE_GGUF)
    _prof.mark('ローカルSSD→GGUF変換・Drive保存')
    print(f'📦 候補GGUF保存完了: {STAGE_GGUF} ({size_mb:.1f} MB)')

    triage = {
        'glossary_fixable': [h for h in best_audit['sem_hits'] if h[1] in GLOSS_DOMS],
        'lora_context': [h for h in best_audit['sem_hits'] if h[1] not in GLOSS_DOMS],
        'form_ng_or_inv': {'ng_hits': best_audit['ng_hits'], 'inv_hits': best_audit['inv_hits']},
    }
    print(
        f"🧭 誤差トリアージ (Dev 159問 / Best Round {best_round}): Glossary対応={len(triage['glossary_fixable'])}件 "
        f"| LoRA文脈={len(triage['lora_context'])}件 | NG/反転={len(best_audit['ng_hits']) + len(best_audit['inv_hits'])}件"
    )
    print('🛡️ 本番 personal_lora.gguf 昇格はセル5（完全ブラインド 1,841問 McNemar検定）で判定します。')

    st_now.setdefault('stage_eval_loss', {})[sk] = best_audit['val_loss']
    st_now[f'stage{sk}_drift'] = best_audit['drift']
    st_now[f'stage{sk}_best_round'] = best_round
    st_now[f'stage{sk}_sem_fail'] = best_audit['sem_fail']
    st_now[f'stage{sk}_lora_ctx_fail'] = best_audit['lora_ctx_fail']
    with open(STATE_FILE, 'w', encoding='utf-8') as f:
        json.dump(st_now, f, ensure_ascii=False, indent=2)
    with open(LOOP_REPORT_FILE, 'w', encoding='utf-8') as f:
        json.dump({'best_round': best_round, 'history': loop_history, 'lora_strength': strength_info, 'error_triage': triage}, f, ensure_ascii=False, indent=2)

    eval_file = os.path.join(work_dir, pipe['eval_report_file'])
    with open(eval_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(best_audit['lines']) + '\n')
    sb_path = os.path.join(work_dir, pipe['scoreboard_file'])
    with open(sb_path, 'a', encoding='utf-8') as f:
        f.write(f'{sk}_r{best_round}\t{best_audit["val_loss"]}\t{len(best_audit["ng_hits"])}\t{best_audit["num_miss"]}\t{best_audit["rep_hits"]}\n')

    _prof.mark('レポート保存')
    _prof.summary()
    return {'best_round': best_round, 'val_loss': best_audit['val_loss'], 'lora_ctx_fail': best_audit['lora_ctx_fail'], 'sem_fail': best_audit['sem_fail']}


_SD_WORDS = {
    'ne': {'1': ('एक',), '2': ('दुई', 'दुइ'), '3': ('तीन',), '4': ('चार',), '5': ('पाँच',), '6': ('छ',), '7': ('सात',), '8': ('आठ',), '9': ('नौ',)},
    'vi': {'1': ('một',), '2': ('hai',), '3': ('ba',), '4': ('bốn', 'tư'), '5': ('năm',), '6': ('sáu',), '7': ('bảy',), '8': ('tám',), '9': ('chín',)},
    'ja': {'1': ('一', 'ひと'), '2': ('二', 'ふた'), '3': ('三', 'みっ'), '4': ('四', 'よん', 'よっ'), '5': ('五', 'いつ'), '6': ('六', 'むっ'), '7': ('七', 'なな'), '8': ('八', 'やっ'), '9': ('九', 'ここの')},
}


def _single_digit_words_ok(src: str, tl: str, gen: str) -> bool:
    """[Drive 12-19 夜 準拠] 原文の数字がすべて 1〜9 の1桁で、訳に対応する数詞（दुई / hai / 二 など）があれば数字落ちとしない。"""
    import re
    nums = re.findall(r'[0-9]+', src)
    words = _SD_WORDS.get(tl, {})
    g = gen.lower()
    return bool(nums) and all(n in words and any(w in g for w in words[n]) for n in nums)


GLOSSARY50_FILE = 'eval_benchmark_glossary_50.jsonl'
FIELD_REG_FILE = 'eval_benchmark_field_regression.jsonl'


def _field_reg_rows(work_dir: str, pipe: dict | None = None) -> list:
    """[Drive v4 Penta-Gate] 現場回帰ベンチ FieldReg-48（過去 1 週間の現場誤訳）。無ければ空。
    用語集は {"src","tgt"} の辞書形式なので、プロンプト用に [原文, 訳] の組へそろえる（Drive 版はここで KeyError になり評価が飛ぶ）。
    正解の言い方の追加はユーザーが決めたものだけを rules の pipeline.field_regression_accept_add = {問題の id: [言い方]} に書く。"""
    import json, os
    p = os.path.join(work_dir, (pipe or {}).get('field_regression_eval_file', FIELD_REG_FILE))
    if not os.path.isfile(p):
        return []
    out, more = [], (pipe or {}).get('field_regression_accept_add') or {}
    with open(p, encoding='utf-8') as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                r['glossary'] = [[g.get('src', ''), g.get('tgt', '')] if isinstance(g, dict) else list(g) for g in (r.get('glossary') or [])]
                r.setdefault('direction', f"{r['sl']}->{r['tl']}")
                r['must_contain_any'] = list(r.get('must_contain_any') or []) + list(more.get(r.get('id')) or [])
                out.append(r)
    return out


WEAK_AREA_FILE = 'eval_benchmark_field_regression_weak.jsonl'


def _weak_area_rows(work_dir: str, pipe: dict | None = None) -> list:
    """[ColabMagi 2026-12-21 ユーザー依頼] 本番の弱い分野を集めた評価（FieldReg と同じ形式・同じ採点）。無ければ空。
    学習・CPO・採取からは隔離する。判定では本番と候補の点を出すだけ（昇格の条件にはまだ入れない）。"""
    return _field_reg_rows(work_dir, {'field_regression_eval_file': (pipe or {}).get('weak_area_eval_file', WEAK_AREA_FILE)})


def _score_field_regression_item(item: dict, pred: str):
    """[Drive v4 と同じ判定] must_contain_any のどれか・must_not_contain が無い・require_digits がそのまま入っている。"""
    import unicodedata
    raw = pred or ''
    if not raw.strip():
        return False, ['empty']
    norm_pred = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', raw)).strip()
    low_pred = norm_pred.lower()
    reasons = []
    must_any = item.get('must_contain_any') or []
    if must_any and not any(unicodedata.normalize('NFKC', kw).lower() in low_pred for kw in must_any):
        reasons.append(f'missing_any({must_any[:3]})')
    for bad in (item.get('must_not_contain') or []):
        _nb = unicodedata.normalize('NFKC', bad)
        if _nb != bad:
            hit = (bad in raw)
        elif re.fullmatch(r'[A-Za-z\u00C0-\u024F\u1E00-\u1EFF ]+', _nb):
            # [Drive v4 12-20 準拠] ラテン文字の禁止語は単語単位で見る（cụ が cục・cụm に当たらないように）
            hit = bool(re.search(r'(?<!\w)' + re.escape(_nb.lower()) + r'(?!\w)', low_pred))
        else:
            hit = (bad in raw) or (_nb.lower() in low_pred)
        if hit:
            reasons.append(f'forbidden({bad})')
    for dig in (item.get('require_digits') or []):
        if dig not in norm_pred:
            reasons.append(f'missing_digit({dig})')
    return (len(reasons) == 0), reasons


def _field_reg_score(items: list, cand: list, base: list | None, min_rate: float, forbid_reg: bool = True,
                     relative_to_baseline: bool = False) -> dict:
    by_cat, by_dir, fails, hits = {}, {}, [], 0
    for it, pr in zip(items, cand):
        ok, rsn = _score_field_regression_item(it, pr)
        hits += int(ok)
        c = by_cat.setdefault(it.get('category', 'other'), [0, 0])
        c[0] += int(ok); c[1] += 1
        d = by_dir.setdefault(it['direction'], [0, 0])
        d[0] += int(ok); d[1] += 1
        if not ok:
            fails.append({'id': it.get('id'), 'category': it.get('category'), 'dir': it['direction'], 'src': it['src'],
                          'pred': pr, 'ref': it.get('ref'), 'reasons': rsn, 'note': it.get('note', '')})
    n = len(items)
    b_hits = sum(int(_score_field_regression_item(it, pr)[0]) for it, pr in zip(items, base)) if base is not None else None
    rate = hits / max(1, n)
    no_reg = b_hits is None or not forbid_reg or hits >= b_hits
    # [ColabMagi 2026-12-20 ユーザー「基準を緩める」] 本番自身が 90% に届かない（36/48=75%）ので、
    # 合格ラインは「90% か本番の合格率の低いほう」＋本番から減らない、にする
    if relative_to_baseline and b_hits is not None:
        min_rate = min(float(min_rate), b_hits / max(1, n))
    return {'n': n, 'hits': hits, 'pass_rate': round(rate, 4), 'baseline_hits': b_hits,
            'baseline_pass_rate': (round(b_hits / max(1, n), 4) if b_hits is not None else None),
            'delta_hits': (hits - b_hits) if b_hits is not None else None, 'min_required': min_rate,
            'guard_ok': rate >= min_rate and no_reg,
            'by_category': {k: f'{v[0]}/{v[1]}' for k, v in by_cat.items()},
            'by_dir': {k: f'{v[0]}/{v[1]}' for k, v in by_dir.items()}, 'failures': fails}


def _near_dup_any(s: str, pool: list, thr: float = 0.9) -> bool:
    """s が pool のどれかと difflib の類似度 thr 以上か（長さと先頭/末尾で先に絞る）。"""
    import difflib
    s = re.sub(r'\s+', '', s)
    for b in pool:  # pool は空白を除いた文字列で渡す
        if abs(len(b) - len(s)) > max(6, len(s) * 0.15) or (s[:3] != b[:3] and s[-3:] != b[-3:]):
            continue
        if difflib.SequenceMatcher(None, s, b).ratio() >= thr:
            return True
    return False


def _glossary50_rows(work_dir: str, pipe: dict | None = None) -> list:
    """[Drive v4] 用語集つき 50 問（未知の固有名詞を用語集どおりに訳せるか）。無ければ空。"""
    import json, os
    p = os.path.join(work_dir, (pipe or {}).get('glossary_eval_file', GLOSSARY50_FILE))
    if not os.path.isfile(p):
        return []
    with open(p, encoding='utf-8') as f:
        return [json.loads(ln) for ln in f if ln.strip()]


DISTILL_FOCUS_FILE = 'distill_focus.json'


def _rule_src_applies(rule: dict, sl: str, tl: str, s: str) -> bool:
    """判定ルールがこの原文に当てはまるか（訳は見ない）。重点ラウンドで「その分野の文」を学習データから選ぶのに使う。"""
    if (rule.get('sl') and rule['sl'] != sl) or (rule.get('tl') and rule['tl'] != tl):
        return False
    if rule.get('check') == 'ne_number_words':
        return bool(_ne_numword_missing(s, ''))
    hit = False
    if rule.get('src_any'):
        if not any(_src_word_hit(w, s, rule.get('src_word_boundary', False)) for w in rule['src_any']):
            return False
        hit = True
    if rule.get('src_regex'):
        if not re.search(rule['src_regex'], s):
            return False
        hit = True
    return hit


def _focus_rows_for_domains(rows: list, cfg: dict, domains: list) -> list:
    """学習データ（rows）のうち、domains の判定ルールが当てはまる原文の行。ベンチの文そのものは使わない（分野単位の重点化）。"""
    if not domains:
        return []
    rules = [r for r in (cfg.get('semantic_weakness_rules') or []) if r.get('domain') in set(domains)]
    out, seen = [], set()
    for r in rows:
        k = (r.get('src_lang'), r.get('tgt_lang'), (r.get('source') or '').strip())
        if not k[2] or k in seen or not (r.get('target') or '').strip():
            continue
        if any(_rule_src_applies(ru, k[0], k[1], k[2]) for ru in rules):
            seen.add(k)
            out.append(r)
    return out


def gate_round_score(rep: dict) -> list:
    """判定結果の良さ（大きいほど良い。辞書順で比べる）: 満たせなかった条件の少なさ・致命エラーの差・Blind 純増・
    FLORES・CareRef の差・FieldReg の差。強化ラウンドで「前より良くなったか」を決め、悪くなったら最良の重みへ戻すのに使う。"""
    reason = (rep or {}).get('promotion_reason') or ''
    n_fail = 0 if (rep or {}).get('promoted') else max(1, len([x for x in reason.split('昇格見送り:')[-1].split('→')[0].split(' / ') if x.strip()]))
    cb, bb = (rep or {}).get('candidate_blind') or {}, (rep or {}).get('baseline_blind') or {}
    crit = int(bb.get('critical_errs', 0) or 0) - int(cb.get('critical_errs', 0) or 0)
    net = int(((rep or {}).get('mcnemar_blind') or {}).get('net_gain', 0) or 0)
    fl = float(((rep or {}).get('flores_200_devtest') or {}).get('delta_overall') or 0.0)
    cr = float(((rep or {}).get('care_ref_200') or {}).get('delta_overall') or 0.0)
    fr = (rep or {}).get('field_regression_48') or {}
    frd = int(fr.get('delta_hits') or 0)
    sem = (rep or {}).get('semantic') or {}
    jd = sem.get('judge') or {}
    cm = sum(float(v.get('delta') or 0.0) for v in (sem.get('comet') or {}).values()) * 100.0  # COMET 0.01 ≒ chrF 1
    return [-n_fail, crit, net + frd + int(jd.get('wins', 0) or 0) - int(jd.get('losses', 0) or 0), round(fl + cr + cm, 3)]


def plan_next_distill_round(work_dir: str = DEFAULT_WORK_DIR, rep: dict = None) -> dict:
    """[ColabMagi 2026-12-20] 判定に落ちた理由から、次の強化ラウンドの重点を決めて distill_focus.json に書く。
    - FLORES（一般文）が本番より低い → 本番を先生にした錨の文を増やし、下がった方向を優先
    - Blind で落ちた分野（判定ルールの domain）→ その分野のルールが当てはまる学習データの文を OPSD の半分まで混ぜる
    - FieldReg-48 で落ちた分類・Glossary-50 の取りこぼしは記録（分類の文は学習データに少ないので数だけ残す）
    ベンチの文そのものは学習に使わない（分野・方向という粒度でだけ重点化する）。"""
    import collections, json, os, time
    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    if rep is None:
        rep = _read_json_safe(os.path.join(work_dir, pipe['stat_eval_report_json'])) or {}
    fails = _read_json_safe(os.path.join(work_dir, pipe['stat_eval_report_json'].replace('.json', '_failures.json'))) or {}
    dom = collections.Counter()
    for r in fails.get('rows') or []:
        if r.get('set') == 'blind' and r.get('change') in ('regressed', 'both_fail'):
            for e in r.get('cand_errs') or []:
                if str(e).startswith('sem:'):
                    dom[e[4:]] += 2 if r['change'] == 'regressed' else 1
    known = {x.get('domain') for x in cfg.get('semantic_weakness_rules') or []}
    focus = [d for d, _ in dom.most_common() if d in known][:4]
    reasons = []
    fl = rep.get('flores_200_devtest') or {}
    weak_dirs = sorted(d for d, v in (fl.get('delta_by_dir') or {}).items() if v is not None and v < 0)
    anchor_n = 400
    if fl and float(fl.get('delta_overall') or 0) < 0:
        anchor_n = 800
        reasons.append(f"一般文 FLORES {float(fl['delta_overall']):+.2f} → 本番を先生にした錨を {anchor_n} 文に（弱い方向 {weak_dirs}）")
    if focus:
        reasons.append(f'Blind で落ちた分野 {dict((d, dom[d]) for d in focus)} → その分野の学習データの文を重点に')
    _om = fl.get('omission') or {}
    if _om.get('candidate') and _om.get('baseline') and _om['candidate'].get('overall', 0) > _om['baseline'].get('overall', 0) + 0.005:
        reasons.append(f"一般文の省略 候補 {_om['candidate']['overall']:.2%} > 本番 {_om['baseline']['overall']:.2%}（錨で本番に寄せる）")
        anchor_n = max(anchor_n, 800)
    fr = rep.get('field_regression_48') or {}
    if fr and not fr.get('guard_ok', True):
        reasons.append(f"FieldReg-48 {fr.get('hits')}/{fr.get('n')}（現行 {fr.get('baseline_hits')}）: 落ちた分類 "
                       + str(sorted({f.get('category') for f in fr.get('failures') or []})))
    plan = {'ts': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime()), 'anchor_n': anchor_n,
            'anchor_dirs': weak_dirs if anchor_n > 400 else [], 'focus_domains': focus,
            'reasons': reasons, 'score': gate_round_score(rep), 'promotion_reason': rep.get('promotion_reason')}
    with open(os.path.join(work_dir, DISTILL_FOCUS_FILE), 'w', encoding='utf-8') as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    print('🧭 [強化ラウンドの作戦] ' + (' / '.join(reasons) if reasons else '特に重点なし（自己蒸留のみ）') + f" | 判定の良さ {plan['score']}")
    return plan


SEMANTIC_CACHE_FILE = 'semantic_cache.json'
FRESH_JUDGE_FILE = 'eval_benchmark_fresh_judge.jsonl'
NEW_MAIN_FILE = 'eval_benchmark_new_main.jsonl'
FRESH_JUDGE_CACHE_FILE = 'fresh_judge_cache.json'


def _fresh_judge_rows(work_dir: str) -> list:
    """まっさらな問題（参考表示だけ）。アプリの会話集などから決まった乱数で抜いた文で、学習・採取・ほかの評価に入れず、
    対訳を作る側（Claude）も中身を読まない。負けの内容を読んで対訳を作っている Blind・CareRef では、作り込みすぎに気づけないため。
    1 行 = {"id","set","sl","tl","src","ref"（無ければ null）}。無ければ空。"""
    import json, os
    path = os.path.join(work_dir, FRESH_JUDGE_FILE)
    if not os.path.isfile(path):
        return []
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    return [r for r in rows if r.get('sl') and r.get('tl') and (r.get('src') or '').strip()]


def _new_main_rows(work_dir: str) -> list:
    """主な判定の新しい問題（tools/new_gate_questions.py）。学習から隔離し、対訳を作る側は中身を読まない。無ければ空。"""
    import json, os
    path = os.path.join(work_dir, NEW_MAIN_FILE)
    if not os.path.isfile(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _import_beside(name: str):
    """このファイルの隣の部品を読み込む（どこから呼ばれても同じ場所を見る）。"""
    import importlib, os, sys
    d = os.path.dirname(os.path.abspath(__file__))
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(name)


def _import_semantic():
    return _import_beside('semantic_eval')


def _semantic_spec(gate: dict, flores=None, care_ref=None, blind=None, fresh=None) -> dict:
    """COMET・判定役 LLM の入力を組む。flores/care_ref = (items, cand_preds, base_preds)、blind = (items, cand, base, cand_pass, base_pass, idx)。
    fresh = まっさらな問題の (items, cand_preds, base_preds)。参考表示だけなので、合否に使う comet_sets / judge_items には混ぜず *_ref に分ける。"""
    sem = gate.get('semantic') or {}
    sets, judge_items = {}, []
    for name, part in (('general', flores), ('care_ref', care_ref)):
        if not part:
            continue
        its, c, b = part
        ix = [i for i, x in enumerate(its) if x.get('ref') and c[i] is not None and b[i] is not None]
        if ix:
            sets[name] = {'src': [its[i]['src'] for i in ix], 'ref': [its[i]['ref'] for i in ix],
                          'cand': [c[i] or '' for i in ix], 'base': [b[i] or '' for i in ix],
                          'dirs': [f"{its[i]['sl']}->{its[i]['tl']}" for i in ix]}
    if blind:
        its, c, b, cp, bp, idx = blind
        ix = [i for i in idx if its[i].get('ref') and c[i] is not None and b[i] is not None]
        if ix:
            sets['blind_ref'] = {'src': [its[i]['src'] for i in ix], 'ref': [its[i]['ref'] for i in ix],
                                 'cand': [c[i] or '' for i in ix], 'base': [b[i] or '' for i in ix],
                                 'dirs': [f"{its[i]['sl']}->{its[i]['tl']}" for i in ix]}
        cand_j = [{'_i': i, 'id': its[i].get('id', i), 'set': 'blind', 'sl': its[i]['sl'], 'tl': its[i]['tl'], 'src': its[i]['src'],
                   'ref': its[i].get('ref'), 'rule_cand': bool(cp[i]), 'rule_base': bool(bp[i])} for i in idx]
        judge_items += cand_j
        jc, jb = {i: c[i] for i in idx}, {i: b[i] for i in idx}
    else:
        jc, jb = {}, {}
    if care_ref:
        its, c, b = care_ref
        for k, x in enumerate(its):
            judge_items.append({'_i': 100000 + k, 'id': x.get('id', k), 'set': 'care_ref', 'sl': x['sl'], 'tl': x['tl'], 'src': x['src'], 'ref': x.get('ref')})
            jc[100000 + k], jb[100000 + k] = c[k], b[k]
    _se = _import_semantic()
    judge_items = _se.judge_pairs(judge_items, [jc[x['_i']] for x in judge_items], [jb[x['_i']] for x in judge_items],
                                  int(sem.get('judge_max_items', 800)))
    spec = {'comet_sets': sets, 'judge_items': judge_items, 'judge_model': sem.get('judge_model', _se.JUDGE_MODEL),
            'judge_margin': float(sem.get('judge_margin', 0.1)), 'n_boot': int(sem.get('bootstrap_samples', 1000)),
            'judge_meaning': bool(sem.get('judge_meaning', False))}
    if fresh:
        its, c, b = fresh
        ix = [i for i, x in enumerate(its) if x.get('ref')]
        spec['comet_sets_ref'] = {'fresh': {'src': [its[i]['src'] for i in ix], 'ref': [its[i]['ref'] for i in ix],
                                            'cand': [c[i] or '' for i in ix], 'base': [b[i] or '' for i in ix],
                                            'dirs': [f"{its[i]['sl']}->{its[i]['tl']}" for i in ix]}} if ix else {}
        spec['judge_items_ref'] = _se.judge_pairs(
            [{'_i': i, 'id': x.get('id', i), 'set': x.get('set', 'fresh'), 'sl': x['sl'], 'tl': x['tl'], 'src': x['src'], 'ref': x.get('ref')}
             for i, x in enumerate(its)], list(c), list(b), int(sem.get('fresh_max_items', 500)))
    return spec


def _run_semantic_eval(work_dir: str, spec: dict, timeout_s: int = 3600) -> dict:
    """子プロセスで COMET・判定役 LLM を動かす（子には GPU を全部見せる）。同じ入力なら前回の結果を再利用。"""
    import hashlib, json, os, subprocess, sys, tempfile
    key = hashlib.sha256(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()[:24]
    cache_p = os.path.join(work_dir, SEMANTIC_CACHE_FILE)
    cache = _read_json_safe(cache_p)
    if isinstance(cache.get(key), dict) and not cache[key].get('errors'):
        print('♻️ [COMET・判定役] 前回の結果を再利用（同じ訳・同じ設定）')
        return cache[key]
    td = tempfile.mkdtemp(prefix='magi_sem_')
    sp, op = os.path.join(td, 'spec.json'), os.path.join(td, 'out.json')
    with open(sp, 'w', encoding='utf-8') as f:
        json.dump(dict(spec, out=op), f, ensure_ascii=False)
    env = dict(os.environ)
    devs = (os.environ.get('MAGI_DDP_DEVICES') or '').strip()
    if devs:
        env['CUDA_VISIBLE_DEVICES'] = devs
    env['PYTHONPATH'] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + env.get('PYTHONPATH', '')
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'semantic_eval.py')
    try:
        subprocess.run([sys.executable, '-u', script, sp], env=env, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        if not (_read_json_safe(op) or {}).get('judge'):  # 本体（COMET・判定役）が終わっていれば、参考表示の途中で切れても使う
            return {'comet': None, 'judge': None, 'errors': [f'timeout {timeout_s}s']}
        print(f'ℹ️ [COMET・判定役] 参考表示の途中で {timeout_s} 秒に達しました。合否に使う分は終わっています')
    res = _read_json_safe(op) or {'comet': None, 'judge': None, 'errors': ['子プロセスが結果を書かずに終了']}
    if not res.get('errors'):
        cache[key] = res
        _write_json_safe(cache_p, cache)
    return res


def _fresh_judge_chrf(sacrebleu, items: list, cand: list, base: list, dirs, n_boot: int = 1000) -> dict:
    """まっさらな問題のうち正解訳つきの分の chrF++（候補−本番）。集計だけを返す。"""
    ix = [i for i, x in enumerate(items) if x.get('ref')]
    keys, refs = [f"{items[i]['sl']}->{items[i]['tl']}" for i in ix], [items[i]['ref'] for i in ix]
    c, b = [cand[i] or '' for i in ix], [base[i] or '' for i in ix]
    out = {'n': len(items), 'n_ref': len(ix), 'delta_overall': 0.0, 'p_two_sided': 1.0, 'candidate': None, 'baseline': None, 'delta_by_dir': {}, 'n_by_dir': {}}
    for x in items:
        d = f"{x['sl']}->{x['tl']}"
        out['n_by_dir'][d] = out['n_by_dir'].get(d, 0) + 1
    if not ix:
        return out
    boot = _bootstrap_by_dir(sacrebleu, keys, c, b, refs, dirs, n_boot=n_boot)
    chrf = lambda p, r: round(sacrebleu.corpus_chrf(p, [r], word_order=2).score, 3)
    out.update(delta_overall=round(float(boot['overall']['delta']), 3), p_two_sided=boot['overall']['p_two_sided'],
               ci95=boot['overall']['ci95'], candidate=chrf(c, refs), baseline=chrf(b, refs))
    for d in dirs:
        k = [i for i, x in enumerate(keys) if x == d]
        if k:
            out['delta_by_dir'][d] = round(chrf([c[i] for i in k], [refs[i] for i in k]) - chrf([b[i] for i in k], [refs[i] for i in k]), 3)
    return out


def _semantic_guards(res: dict, gate: dict) -> dict:
    """ユーザー 2026-12-20 の選択: COMET が本番より有意に下がる、または判定役で本番が有意に勝つなら昇格しない。測れなかったものは止めない（未測定）。"""
    _se = _import_semantic()
    sem = gate.get('semantic') or {}
    alpha = float(sem.get('alpha', 0.05))
    fails, notes = [], []
    comet = (res or {}).get('comet') or {}
    if not comet:
        notes.append('COMET 未測定')
    for name, s in comet.items():
        if sem.get('comet_guard', True) and not _se.comet_guard(s, alpha, float(sem.get('comet_min_drop', 0.0))):
            fails.append(f"COMET {name} 有意に低下({s['delta']:+.4f}, p={s['p_two_sided']})")
    j = (res or {}).get('judge')
    if not j:
        notes.append('判定役 LLM 未測定')
    elif sem.get('judge_guard', True) and not _se.judge_guard(j, alpha):
        fails.append(f"判定役 LLM で本番が有意に優勢(候補{j['wins']}勝/本番{j['losses']}勝, p={j['p_sign']})")
    import os
    if notes and os.environ.get('MAGI_SEMANTIC_REQUIRED') == '1':
        # Colab（GPU 1 枚で判定役が載らない等）: 測れていない条件があるなら合格にしない → Kaggle での再判定に回す
        fails.append('未測定の条件あり（' + '・'.join(notes) + '）→ この環境では合格にしない')
    return {'ok': not fails, 'fails': fails, 'notes': notes}


def _non_inferiority_check(mc: dict, reg_rate: float, gate: dict, ni: dict, cand_crit: int, base_crit: int,
                           flores: dict = None, care_ref: dict = None) -> dict:
    """非劣性ゲート: (1) Blind が有意に悪くない（純減が p<基準 でない・純減が上限以内・退行率が上限以内）
    (2) FLORES / CareRef がブートストラップで有意に悪くない（95%CI の上端が 0 以上）(3) どこかで勝つ
    （Blind 純増 > 0 / 致命エラーが少ない / CareRef の差 > 0 / FLORES の差 > 0）。戻り値 {'ok', 'why'}。"""
    why, bad = [], []
    net, p = int(mc['net_gain']), float(mc['p_exact'])
    if net < 0 and p < float(gate.get('require_p_lt', 0.05)):
        bad.append(f'Blind が有意に悪い(純増{net:+d}, p={p:.3g})')
    elif net < -int(ni.get('max_blind_net_loss', 5)):
        bad.append(f"Blind の純減が大きい({net:+d} < -{int(ni.get('max_blind_net_loss', 5))})")
    if reg_rate > float(gate.get('max_regression_rate', 0.01)):
        bad.append(f'退行率{reg_rate * 100:.2f}%')

    def _ci_hi(summ):
        b = (summ or {}).get('bootstrap') or {}
        b = b.get('overall', b) if isinstance(b, dict) else {}
        ci = b.get('ci95') if isinstance(b, dict) else None
        return float(ci[1]) if ci else None

    for name, summ in (('FLORES', flores), ('CareRef', care_ref)):
        if not summ:
            continue
        hi = _ci_hi(summ)
        if hi is not None and hi < 0:
            bad.append(f"{name} が有意に悪い({summ['delta_overall']:+.2f}, CI上端{hi:+.2f})")
        elif hi is None and float(summ['delta_overall']) < 0:
            bad.append(f"{name} が悪い({summ['delta_overall']:+.2f}, 検定なし)")
    wins = []
    if net > 0:
        wins.append(f'Blind 純増{net:+d}')
    if cand_crit < base_crit:
        wins.append(f'致命エラー{cand_crit}<{base_crit}')
    if care_ref and float(care_ref['delta_overall']) > 0:
        wins.append(f"CareRef {care_ref['delta_overall']:+.2f}")
    if flores and float(flores['delta_overall']) > 0:
        wins.append(f"FLORES {flores['delta_overall']:+.2f}")
    if not wins:
        bad.append('どの物差しでも勝っていない')
    why = ('勝ち: ' + '・'.join(wins) if wins else '') + (' / ' if wins and bad else '') + ('不可: ' + '・'.join(bad) if bad else '')
    return {'ok': not bad, 'why': why, 'wins': wins, 'bad': bad}


def _glossary50_score(items: list, cand: list, base: list | None, min_rate: float) -> dict:
    """訳文に expected_term が入っているか（大文字小文字は無視）。候補の通過率が min_rate 以上で guard_ok。"""
    def _hits(preds):
        return [int(it['expected_term'].lower() in (pr or '').lower()) for it, pr in zip(items, preds)]
    hc = _hits(cand)
    by = {}
    for it, h in zip(items, hc):
        d = it.get('direction') or f"{it['sl']}->{it['tl']}"
        a = by.setdefault(d, [0, 0])
        a[0] += h
        a[1] += 1
    rate = sum(hc) / max(1, len(items))
    out = {'n': len(items), 'hits': sum(hc), 'pass_rate': round(rate, 4), 'min_required': min_rate,
           'guard_ok': rate >= min_rate, 'by_dir': {d: f'{v[0]}/{v[1]}' for d, v in by.items()},
           'missed': [it['id'] for it, h in zip(items, hc) if not h][:20]}
    if base is not None:
        out['baseline_hits'] = sum(_hits(base))
    return out


def _care_ref_rows(work_dir: str) -> list:
    """介護の正解訳つき難問 CareRef-200（eval_benchmark_care_ref_200.jsonl）。無ければ空。"""
    import json, os
    p = os.path.join(work_dir, CARE_REF_FILE)
    if not os.path.isfile(p):
        return []
    with open(p, encoding='utf-8') as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _score_gate_outputs(items, gens, cfg: dict):
    """ゲート（Cell5）と同じ採点。訳だけあれば GPU なしで採点し直せるよう関数に出した（[ColabMagi 2026-12-19]）。"""
    import collections, re
    NG_STRICT = tuple(cfg['data_prep']['ng_ne_strict'])
    AUDIT_INV = cfg['audit_inversion_rules']
    SEM_RULES = cfg['semantic_weakness_rules']
    per_pass, per_crit, per_errs = [], [], []
    err_counts = collections.Counter()
    sem_dom_counts = collections.Counter()
    for it, gen in zip(items, gens):
        sl, tl, src = it['sl'], it['tl'], it['src']
        form_errs = []
        if not gen:
            form_errs.append('empty')
        if tl == 'ne' and any(ng in gen for ng in NG_STRICT):
            form_errs.append('ng_strict')
        for ir in AUDIT_INV:
            if _rule_matches(ir, sl, tl, src, gen):
                form_errs.append(ir['reason'])
        if re.search(r'[0-9]', src) and not re.search(r'[0-9०-९]', gen) and not _single_digit_words_ok(src, tl, gen):
            form_errs.append('num_miss')
        if (
            re.search(r'(.{4,20})\1{2,}', gen)
            or re.search(r'(\S{1,12})(?:\s+\1){3,}', gen)
            or re.search(r'(?<!\S)(\S{2,})(?:\s+\1){2,}(?!\S)', gen)
        ):
            form_errs.append('repetition')
        if '<|plamo:' in gen:
            form_errs.append('special_tok')
        if (
            gen == src
            or (tl == 'ne' and re.search(r'[ぁ-んァ-ヶ一-龥]', gen))
            or (tl == 'vi' and re.search(r'[ぁ-んァ-ヶ一-龥\u0900-\u097F]', gen))
            or (tl == 'ja' and re.search(r'[\u0900-\u097F]', gen))
        ):
            form_errs.append('copy_or_script')
        min_ratio = 0.15 if tl == 'ja' else 0.25
        if gen and (len(gen) < max(2, int(len(src) * min_ratio)) or len(gen) > max(120, int(len(src) * 4.5))):
            form_errs.append('len_anom')
        sem_hits = [sr['domain'] for sr in SEM_RULES if _rule_matches(sr, sl, tl, src, gen)]
        for e in form_errs:
            err_counts[e] += 1
        for d in sem_hits:
            sem_dom_counts[d] += 1
        per_pass.append(len(form_errs) == 0 and len(sem_hits) == 0)
        per_errs.append(form_errs + [f'sem:{d}' for d in sem_hits])
        per_crit.append(('empty' in form_errs) or ('special_tok' in form_errs) or any('prohibition_flip' in x for x in form_errs) or any('prohibition_flip' in x for x in sem_hits))
    return {
        'per_pass': per_pass,
        'per_crit': per_crit,
        'per_errs': per_errs,
        'gens': list(gens),
        'error_counts': dict(err_counts),
        'semantic_domain_counts': dict(sem_dom_counts),
    }


# ---------------------------------------------------------------------------------------------------------------
# [ColabMagi 2026-12-21 ユーザー選択] アプリと同じ前処理: ネパール語の数詞をアラビア数字へ（写しは pipeline/ne_numbers.py）。
# アプリは ne->ja の入口で必ず通すので、通さずに測ると「実際には起きない数詞の誤り」で候補どうしを比べることになる。
def _ne_numbers_to_digits(text: str) -> str:
    """सत्तरी मिनेट -> 70 मिनेट / सवा दुई बजे -> 2:15 बजे / अठतीस करोड -> 380000000 / ०-९ -> 0-9。
    1 桁の数の単独（छ など）・語尾の付いた形（सत्तरीको）・時刻でない半端（सवा दुई घण्टा）は変えない。"""
    import os
    import sys
    try:
        import ne_numbers
    except ImportError:  # パッケージとして読まれたとき（pipeline.reboot_v2_pipeline）
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ne_numbers
    return ne_numbers.for_ne_ja(text)


def _app_preprocess_fn(gate: dict):
    """判定のとき原文に通す前処理（rules stat_eval.blind_promotion_gate.app_preprocess.ne_numbers, 既定 True）。(sl, src) -> src"""
    on = bool((gate.get('app_preprocess') or {}).get('ne_numbers', True))
    return (lambda sl, src: _ne_numbers_to_digits(src) if sl == 'ne' else src) if on else (lambda sl, src: src)


def _near_same_outputs(xs, ys) -> bool:
    """半精度の丸め差か、本当の不具合かを見分ける。丸め差は語尾や 1 語が入れ替わるだけで文はほぼ同じ、
    不具合（KV-Cache・パディングの取り違え）は文ごと崩れる。4 文以上で、全文が 4 割以上・平均 75% 以上一致なら丸め差とみなす
    （長い文は途中の 1 語が変わると後ろの言い回しも変わるので、基準は緩めに置く。不具合のときは 3 割にも届かない）。
    長い一般文（FLORES）は 4 文中 2 文で語が入れ替わることがあり、「3 文以上が完全一致」では足りなかった（2026-12-22 実測）。"""
    import difflib
    if len(xs) < 4 or len(xs) != len(ys):
        return False
    rs = [1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(xs, ys)]
    return min(rs) >= 0.4 and sum(rs) / len(rs) >= 0.75 and all(bool(a.strip()) == bool(b.strip()) for a, b in zip(xs, ys))


def _care_ref_anchor(work_dir: str, items: list, cand_name: str, cache: dict | None = None, cur_key: str = ''):
    """累積の低下を見るための固定の比較相手（今の本番より前の本番の CareRef 訳）。表示専用で、合否には使わない。
    care_ref_anchor.json が無ければ 1 回だけ作る。元は、訳の保管（care_ref_cache.json。鍵は 名前|重みの指紋|問題の指紋|モデル|精度）に残る
    「問題と精度が同じで、重みが今の本番（cur_key）と違う本番」の最後のもの。無ければ前回のゲートの出力（base 訳）を使うが、それが今の本番の訳と
    同じなら作らない（昇格の直後のゲートは base がもう新しい本番なので、累積の比較にならない。2026-12-22 に実際に起きた）。
    問題の並びが今の CareRef と違うときは使わない（None）。
    プロンプトの形（_PROMPT['form']）を変えると訳の条件がそろわないので、比較相手は形ごとに別のファイルに持ち、別の形の出力からは作らない。"""
    import os
    form = _PROMPT['form']
    path = os.path.join(work_dir, 'care_ref_anchor.json' if form == 'train' else f'care_ref_anchor_{form}.json')
    srcs = [x['src'] for x in items]
    anc = _read_json_safe(path)
    if not (isinstance(anc, dict) and anc.get('preds')):
        cache, cur = cache or {}, cur_key.split('|')
        old = [(k.split('|'), v) for k, v in cache.items() if len(cur) >= 3 and k.split('|')[0] == cur[0]
               and k.split('|')[2:] == cur[2:] and k.split('|')[1] != cur[1] and len(v.get('preds') or []) == len(srcs)]
        if old:
            anc = {'label': f'今の本番の前の本番 {old[-1][0][1][:8]}', 'srcs': srcs, 'preds': list(old[-1][1]['preds'])}
        else:
            prev = _read_json_safe(os.path.join(work_dir, f'stat_eval_care_ref_outputs_{cand_name}.json'))
            its = (prev or {}).get('items') if isinstance(prev, dict) and prev.get('prompt_form', 'train') == form else None
            if not its or [x.get('src') for x in its] != srcs or not all(isinstance(x.get('base'), str) for x in its):
                return None
            if [x['base'] for x in its] == (cache.get(cur_key) or {}).get('preds'):
                return None
            anc = {'label': f"{prev.get('baseline', '前の本番')}（前回の判定のときの本番）", 'srcs': srcs, 'preds': [x['base'] for x in its]}
        _write_json_safe(path, anc)
    if anc.get('srcs') != srcs or len(anc['preds']) != len(srcs):
        return None
    return anc


def _care_ref_guard_ok(delta: float, p_two_sided, gate: dict) -> bool:
    """介護 200 問（CareRef-200）の chrF++ の守り。
    [ユーザー選択 2026-12-22] 200 問では差が ±1 程度ぶれ、固定の -0.20 は誤差で止まる（-0.54・p=0.25 で、同じ問題の COMET は候補が上）。
    mode='significant': 差が有意に悪い（差 < 0 かつ p < alpha）とき、または下限（hard_floor, -1.0）より悪いときだけ止める。
    mode='fixed'（設定が無いとき）: 今までどおり care_ref_min_delta_guard（-0.20）より悪ければ止める。"""
    g = gate.get('care_ref_guard') or {}
    if str(g.get('mode', 'fixed')) != 'significant':
        return float(delta) >= float(gate.get('care_ref_min_delta_guard', -0.20))
    if float(delta) < float(g.get('hard_floor', -1.0)):
        return False
    try:
        sig_worse = float(delta) < 0.0 and float(p_two_sided) < float(g.get('alpha', 0.05))
    except (TypeError, ValueError):
        sig_worse = float(delta) < float(gate.get('care_ref_min_delta_guard', -0.20))  # p が無いときは今までの基準
    return not sig_worse


def _model_is_half(model) -> bool:
    """重みのどれかが半精度（bf16/fp16）か。最初の重みだけを見ると、LoRA や埋め込みが fp32 のままのモデルで見誤る。"""
    try:
        import torch as _t
        return any(p.dtype in (_t.bfloat16, _t.float16) for p in model.parameters())
    except Exception:
        return False


def _cpo_more_passes_ok(n_done: int, acc: float, prev_acc, loss: float, base_loss: float, max_inc: float, min_gain: float):
    """CPO の次の回へ進んでよいか。2 回目までは今までどおり進む。3 回目以降は、直前の回で正しい訳を選ぶ率が min_gain 以上
    上がっていて、Phase 2 後からの eval_loss の悪化が上限の半分以内のときだけ。戻り値 (進む?, 止める理由)。"""
    if n_done < 2:
        return True, ''
    if prev_acc is None:  # 再開直後で前の回の値が無い → 安全側で止める
        return False, '再開後で前の回の値が無い'
    if float(acc) - float(prev_acc) < float(min_gain):
        return False, f'正しい訳を選ぶ率の伸びが小さい（{float(prev_acc) * 100:.1f}% → {float(acc) * 100:.1f}%）'
    if float(loss) - float(base_loss) > float(max_inc) / 2.0:
        return False, f'eval_loss の悪化が上限の半分を超えた（{float(base_loss):.4f} → {float(loss):.4f}）'
    return True, ''


def _significant_gain_check(gate: dict, mc: dict, reg_rate: float, flores: dict, semantic: dict) -> dict:
    """[ColabMagi 2026-12-21 ユーザー選択] 「統計的に有意な改善」での昇格候補:
    Blind が非劣化（純増 >= 0・退行率が上限以内）で、一般文の chrF++ が有意に上（ブートストラップ 95%CI の下端 > 0）、
    かつ一般文の COMET も有意に上（差 > 0, p < alpha）。致命エラー・各ガード・判定役 LLM は呼び出し側の共通条件で見る。"""
    cfg = gate.get('significant_gain') or {}
    if not cfg.get('enabled', False):
        return {'ok': False, 'why': '無効', 'enabled': False}
    alpha, bad = float(cfg.get('alpha', 0.05)), []
    if int(mc['net_gain']) < 0:
        bad.append(f"Blind 純増{int(mc['net_gain']):+d}")
    if reg_rate > float(gate.get('max_regression_rate', 0.01)):
        bad.append(f'退行率{reg_rate * 100:.2f}%')
    ob = (((flores or {}).get('bootstrap') or {}).get('overall')) or {}
    ci = ob.get('ci95')
    if not ci:
        bad.append('一般文 chrF++ の検定なし')
    elif float(ci[0]) <= 0:
        bad.append(f"一般文 chrF++ が有意でない(CI下端{float(ci[0]):+.2f})")
    cg = (((semantic or {}).get('comet') or {}).get(str(cfg.get('comet_set', 'general')))) or {}
    if not cg:
        bad.append('一般文 COMET 未測定')
    elif not (float(cg.get('delta', 0)) > 0 and float(cg.get('p_two_sided', 1)) < alpha):
        bad.append(f"一般文 COMET が有意でない({float(cg.get('delta', 0)):+.4f}, p={cg.get('p_two_sided')})")
    why = ('不可: ' + '・'.join(bad)) if bad else (f"一般文 chrF++ {float(flores['delta_overall']):+.2f}（CI下端{float(ci[0]):+.2f}）・COMET {float(cg['delta']):+.4f}（p={cg['p_two_sided']}）")
    return {'ok': not bad, 'why': why, 'enabled': True, 'bad': bad}


def run_blind_statistical_gate_2000(
    work_dir: str = DEFAULT_WORK_DIR,
    out_dir: str = DEFAULT_OUT_DIR,
    compare_baseline: bool = True,
):
    """セル5：完全ブラインド 1,841問 統計昇格ゲート（Wilson 95%CI・両側McNemar・方向別劣化0・致命エラー0・GGUF鮮度保証）。"""
    _install_plamo_kv_fix()
    import collections, gc, json, os, re, shutil, time, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    _prof = _PhaseProfiler('Cell5:BlindStatGate')
    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    stat_cfg = cfg['stat_eval']
    gate = stat_cfg['blind_promotion_gate']

    MODEL_ID = pipe['model_id']
    BENCH_PATH = os.path.join(work_dir, pipe['stat_eval_benchmark_file'])
    assert os.path.exists(BENCH_PATH), f'❌ 2000問ベンチマークが見つかりません: {BENCH_PATH}'
    with open(BENCH_PATH, encoding='utf-8') as f:
        bench = json.load(f)
    items = bench['items']
    NG_STRICT = tuple(cfg['data_prep']['ng_ne_strict'])
    AUDIT_INV = cfg['audit_inversion_rules']
    SEM_RULES = cfg['semantic_weakness_rules']
    _prof.mark('2000問ベンチマーク読込')

    rt = _configure_runtime_resources(torch)
    has_cuda, use_bf16 = rt['has_cuda'], rt['use_bf16']
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float32
    init_bs = max(int(stat_cfg['batch_size_bf16'] if use_bf16 else stat_cfg['batch_size_fp32']), rt['inf_bs'])
    print(f'⚡ リソース最適化: GPU={rt["gpu_name"]} ({rt["vram_gb"]:.1f}GB) | 推論BS={init_bs} | bf16={use_bf16}')
    max_new_toks = int(stat_cfg['max_new_tokens'])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    TAG_ID = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
    STOP_IDS = list({tid for tid in [tokenizer.eos_token_id, TAG_ID] if tid is not None and tid >= 0})

    # [ColabMagi 2026-12-21] アプリと同じ前処理（ネパール語の数詞→数字）を原文に通してから訳させる。採点は元の原文で行う
    _ps = _app_preprocess_fn((stat_cfg.get('blind_promotion_gate') or {}))
    _n_pre = sum(1 for it in items if _ps(it['sl'], it['src']) != it['src'])
    if _n_pre:
        print(f'🔢 [アプリと同じ前処理] ネパール語の数詞→数字: Blind/Dev {_n_pre} 問の原文に適用（候補・本番とも同じ）')
    prompts = [_build_pfml3_prefix({'src_lang': it['sl'], 'tgt_lang': it['tl'], 'source': _ps(it['sl'], it['src'])}) for it in items]

    # [ColabMagi 2026-12-18] 同じ重み・同じ問題・同じ精度/設定の訳は再利用（貪欲デコードで決定的）。
    # 本番アダプタは毎回同じなので、2回目以降のゲートは候補ぶんの推論だけで済む。
    import hashlib as _hl
    _gen_cache_dir = os.path.join(work_dir, 'gen_cache')
    _prompts_sig = _hl.sha256('\n'.join(prompts).encode('utf-8')).hexdigest()[:16]

    def _gen_cache_key(adapter_name: str) -> str:
        sig = _adapter_sig(work_dir, adapter_name)
        if sig == 'nofile':
            return ''
        raw = f'{adapter_name}|{sig}|{_prompts_sig}|{max_new_toks}|{MODEL_ID}|{eval_dtype}'
        return _hl.sha256(raw.encode('utf-8')).hexdigest()[:20]

    def _eval_adapter(adapter_name: str, force_sync: bool = False):
        local_p = _stage_adapter_from_drive(work_dir, out_dir, adapter_name, local_prefix='stat_stage_', force_sync=force_sync)
        _ck = _gen_cache_key(adapter_name)
        _cp = os.path.join(_gen_cache_dir, f'{_ck}.json') if _ck else ''
        if _cp:
            _cached = _read_json_safe(_cp)
            if isinstance(_cached, dict) and isinstance(_cached.get('gens'), list) and len(_cached['gens']) == len(prompts):
                print(f'♻️ {adapter_name}: 同じ重み・同じ問題の訳を再利用（推論を省略, {len(prompts)}問）')
                _prof.mark(f'{adapter_name} 2000問 訳キャッシュ再利用')
                return list(_cached['gens'])
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'), trust_remote_code=True)
        base.config.use_cache = False
        m = PeftModel.from_pretrained(base, local_p, is_trainable=False)
        if hasattr(m, 'activation_checkpointing_disable'):
            m.activation_checkpointing_disable()
        elif hasattr(m, 'gradient_checkpointing_disable'):
            m.gradient_checkpointing_disable()
        m.eval()
        t0 = time.perf_counter()
        gens = _translate_batched_safe(m, tokenizer, prompts, STOP_IDS, init_bs=init_bs, max_new_toks=max_new_toks, label=adapter_name, log_every=250)
        dt = max(1e-6, time.perf_counter() - t0)
        _prof.mark(f'{adapter_name} 2000問推論 ({len(prompts)/dt:.1f}問/秒)')
        if _cp:
            try:
                os.makedirs(_gen_cache_dir, exist_ok=True)
                _write_json_safe(_cp, {'adapter': adapter_name, 'n': len(gens), 'gens': list(gens)})
                _old = sorted((os.path.join(_gen_cache_dir, f) for f in os.listdir(_gen_cache_dir) if f.endswith('.json')),
                              key=os.path.getmtime)
                for f in _old[:-6]:  # 新しい6件だけ残す
                    os.remove(f)
            except Exception as e:
                print(f'⚠️ 訳キャッシュを保存できません（次回は推論し直します）: {e}')
        del m, base
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        return gens

    def _score_outputs(gens):
        return _score_gate_outputs(items, gens, cfg)

    dev_cats = set(stat_cfg['dev_categories'])
    blind_indices = [i for i, it in enumerate(items) if it['category'] not in dev_cats]
    dev_indices = [i for i, it in enumerate(items) if it['category'] in dev_cats]
    expected_blind_n = int(stat_cfg.get('expected_blind_count', 1841))
    assert len(blind_indices) == expected_blind_n, (
        f'❌ ブラインド問題数が想定と不一致: {len(blind_indices)}件 vs 想定{expected_blind_n}件'
    )
    bench159_path = os.path.join(work_dir, pipe['eval_benchmark_file'])
    if os.path.isfile(bench159_path):
        with open(bench159_path, encoding='utf-8') as f:
            b159 = json.load(f)
        dev159_keys = {(sl, tl, s.strip()) for sl, tl, s in b159['std_tests'] + b159['unseen_tests']}
        bench_dev_keys = {(items[i]['sl'], items[i]['tl'], items[i]['src'].strip()) for i in dev_indices}
        bench_blind_keys = {(items[i]['sl'], items[i]['tl'], items[i]['src'].strip()) for i in blind_indices}
        assert bench_dev_keys == dev159_keys, (
            f'❌ Dev159ファイルと2000問内dev_categoriesが不一致: '
            f'only_in_2000={len(bench_dev_keys - dev159_keys)}, only_in_159={len(dev159_keys - bench_dev_keys)}'
        )
        assert len(bench_blind_keys & dev159_keys) == 0, (
            f'❌ Dev159問題がブラインド側に混入: {len(bench_blind_keys & dev159_keys)}件'
        )
        print(f'🛡️ ブラインド整合性確認OK: Blind={len(blind_indices)}問 / Dev={len(dev_indices)}問（Dev159完全一致・重複0）')
    DIRS = ('ja->ne', 'ne->ja', 'ja->vi', 'vi->ja')

    def _summarize_subset(scored: dict, idx_list: list):
        n = len(idx_list)
        k = sum(1 for i in idx_list if scored['per_pass'][i])
        crit = sum(1 for i in idx_list if scored['per_crit'][i])
        p, lo, hi = _wilson_ci(k, n)
        by_dir = {}
        for d in DIRS:
            d_idx = [i for i in idx_list if f"{items[i]['sl']}->{items[i]['tl']}" == d]
            dk = sum(1 for i in d_idx if scored['per_pass'][i])
            dp, dlo, dhi = _wilson_ci(dk, len(d_idx))
            by_dir[d] = {'n': len(d_idx), 'pass': dk, 'pass_rate': round(dp * 100, 2), 'ci95': [round(dlo * 100, 2), round(dhi * 100, 2)]}
        return {'n': n, 'pass': k, 'pass_rate': round(p * 100, 2), 'ci95': [round(lo * 100, 2), round(hi * 100, 2)], 'critical_errs': crit, 'by_direction': by_dir}

    cand_name = pipe['output_adapter_name']
    cand_sc = _score_outputs(_eval_adapter(cand_name, force_sync=True))
    cand_all = _summarize_subset(cand_sc, list(range(len(items))))
    cand_blind = _summarize_subset(cand_sc, blind_indices)
    cand_dev = _summarize_subset(cand_sc, dev_indices)

    base_name, base_sc, base_blind, mcnemar_blind = None, None, None, None
    mcnemar_blind_by_dir = {}
    promoted = False
    promo_reason = 'ベースライン比較未実施のため昇格判定スキップ'

    if compare_baseline:
        base_candidates = ['adapter_production_current'] + list(pipe['baseline_adapter_candidates'])
        for bn in base_candidates:
            if bn != cand_name and os.path.isfile(os.path.join(work_dir, bn, 'adapter_config.json')):
                base_name = bn
                break
        if base_name:
            base_sc = _score_outputs(_eval_adapter(base_name))
            base_blind = _summarize_subset(base_sc, blind_indices)
            b_bl = sum(1 for i in blind_indices if base_sc['per_pass'][i] and not cand_sc['per_pass'][i])
            c_bl = sum(1 for i in blind_indices if not base_sc['per_pass'][i] and cand_sc['per_pass'][i])
            mcnemar_blind = _mcnemar_exact_test(b_bl, c_bl)

            sig_reg_dirs = []
            for d in DIRS:
                b_d = sum(1 for i in blind_indices if f"{items[i]['sl']}->{items[i]['tl']}" == d and base_sc['per_pass'][i] and not cand_sc['per_pass'][i])
                c_d = sum(1 for i in blind_indices if f"{items[i]['sl']}->{items[i]['tl']}" == d and not base_sc['per_pass'][i] and cand_sc['per_pass'][i])
                mc_d = _mcnemar_exact_test(b_d, c_d)
                mcnemar_blind_by_dir[d] = mc_d
                if mc_d['net_gain'] < 0 and mc_d['p_exact'] < float(gate['require_p_lt']):
                    sig_reg_dirs.append(d)

            reg_rate = b_bl / max(1, len(blind_indices))
            stat_ok = (
                mcnemar_blind['p_exact'] < float(gate['require_p_lt'])
                and mcnemar_blind['net_gain'] > int(gate['require_net_gain_gt'])
                and reg_rate <= float(gate['max_regression_rate'])
            )
            dir_ok = (not gate.get('forbid_direction_sig_regression', True)) or (len(sig_reg_dirs) == 0)
            crit_ok = (not gate.get('require_critical_err_le_base', True)) or (cand_blind['critical_errs'] <= base_blind['critical_errs'])

            stage_gguf = os.path.join(work_dir, pipe['stage_gguf_name'])
            latest_gguf = os.path.join(work_dir, pipe['latest_gguf_name'])
            backup_gguf = os.path.join(work_dir, pipe['backup_gguf_name'])
            cand_w = os.path.join(work_dir, cand_name, 'adapter_model.safetensors')
            fresh_ok = os.path.exists(stage_gguf)
            if fresh_ok and gate.get('require_gguf_freshness', True) and os.path.exists(cand_w):
                fresh_ok = (os.path.getmtime(stage_gguf) >= os.path.getmtime(cand_w) - 5.0)

            # --- External FLORES-200 devtest chrF++ Dual-Gate Evaluation ---
            flores_summary = None
            flores_guard_ok = True
            flores_promote_ok = False
            # [ColabMagi 2026-12-18] FLORES-200 を確実に動かす: 複数の場所を探す / 中身を検証 / sacrebleu を自動導入 /
            # 同じアダプターのスコアは再利用（キャッシュ） / 動かなかったら理由を大きく表示し、レポートにも残す
            flores_status = 'not_run'
            try:
                _f_name = pipe.get('external_flores_gz', 'external_bench_flores200_devtest_4dir.jsonl.gz')
                flores_gz, _f_searched = _find_flores_file(work_dir, out_dir, _f_name)
                if not flores_gz:
                    flores_status = 'missing_file'
                    print('\n' + '!' * 72)
                    print(f'⚠️⚠️ FLORES-200 を実行できません: {_f_name} が見つかりません')
                    print('   探した場所: ' + ' | '.join(_f_searched))
                    print('   Colab なら: ランタイムを再起動して Cell 1 から（Drive の新しいファイルが見えていないことがあります）')
                    print('!' * 72 + '\n')
                else:
                    _per_dir = int(stat_cfg.get('flores_per_dir', 250))
                    _f_items, _f_counts, _f_keys = _load_flores_items(flores_gz, DIRS, _per_dir)
                    print(f"🌍 [FLORES-200] {flores_gz} | 方向別={_f_counts} (上限 {_per_dir}/方向)")
                    # [ColabMagi 2026-12-20] 評価データを増やす: FLORES dev・NTREX-128 も同じ一般文の物差しに足す（学習には使っていない外部ベンチ）
                    _f_items = _merge_extra_general_bench(_f_items, work_dir, out_dir, pipe, DIRS, _per_dir)
                    _f_counts = {d: sum(1 for x in _f_items if f"{x['sl']}->{x['tl']}" == d) for d in DIRS}
                    if not _f_items:
                        flores_status = 'no_items'
                        print(f"⚠️⚠️ FLORES-200: 使える行が0件（列名={sorted(_f_keys)}）→ 実行できません")
                    else:
                        _sacrebleu = _import_sacrebleu()
                        _f_cache_path = os.path.join(work_dir, 'flores_cache.json')
                        _f_cache = _read_json_safe(_f_cache_path)
                        _f_sig = _flores_items_sig([dict(x, src=_ps(x['sl'], x['src'])) for x in _f_items])
                        _f_prompts = [_build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': _ps(x['sl'], x['src'])}) for x in _f_items]
                        _f_refs = [x['ref'] for x in _f_items]
                        _f_keys_dir = [f"{x['sl']}->{x['tl']}" for x in _f_items]
                        _shared_holder = {'bm': None}

                        def _eval_flores_chrf(adp_name: str):
                            _key = f"{adp_name}|{_adapter_sig(work_dir, adp_name)}|{_f_sig}|{MODEL_ID}|{eval_dtype}"
                            if _key in _f_cache and _f_cache[_key].get('preds'):
                                print(f"♻️ [FLORES-200] {adp_name}: 前回の結果を再利用（同じアダプター・同じ問題）overall chrF++={_f_cache[_key]['overall']:.2f}")
                                return _f_cache[_key]
                            _t_fl = time.time()
                            if _shared_holder['bm'] is None:
                                _shared_holder['bm'] = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'))
                            _adp_dir = _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False)
                            _md = PeftModel.from_pretrained(_shared_holder['bm'], _adp_dir)
                            _md.eval()
                            _f_preds = _translate_batched_safe(_md, tokenizer, _f_prompts, STOP_IDS, init_bs=init_bs, max_new_toks=256, label=f'FLORES:{adp_name}')
                            _sc = {'overall': round(_sacrebleu.corpus_chrf(_f_preds, [_f_refs], word_order=2).score, 3),
                                   'preds': list(_f_preds)}  # 訳も残す（ブートストラップ検定用）
                            for d in DIRS:
                                _dp = [_f_preds[i] for i, x in enumerate(_f_items) if f"{x['sl']}->{x['tl']}" == d]
                                _dr = [_f_refs[i] for i, x in enumerate(_f_items) if f"{x['sl']}->{x['tl']}" == d]
                                _sc[d] = round(_sacrebleu.corpus_chrf(_dp, [_dr], word_order=2).score, 3) if _dp else None
                            _shared_holder['bm'] = _md.unload()
                            if hasattr(_shared_holder['bm'], 'peft_config'):
                                try:
                                    delattr(_shared_holder['bm'], 'peft_config')
                                except Exception:
                                    pass
                            del _md
                            if has_cuda:
                                torch.cuda.empty_cache()
                            print(f"🌍 [FLORES-200] {adp_name}: overall chrF++={_sc['overall']:.2f} ({time.time()-_t_fl:.1f}s)")
                            _f_cache[_key] = _sc
                            _write_json_safe(_f_cache_path, _f_cache)
                            return _sc
                        _fc = _eval_flores_chrf(cand_name)
                        _fb = _eval_flores_chrf(base_name)
                        _shared_holder['bm'] = None
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                        _f_delta = round(_fc['overall'] - _fb['overall'], 3)
                        _f_boot = None
                        try:
                            _f_boot = _bootstrap_by_dir(_sacrebleu, [f"{x['sl']}->{x['tl']}" for x in _f_items],
                                                        _fc['preds'], _fb['preds'], _f_refs, DIRS,
                                                        n_boot=int(stat_cfg.get('bootstrap_samples', 1000)))
                            _ob = _f_boot['overall']
                            print(f"📊 [FLORES-200] ブートストラップ: 差 {_ob['delta']:+.2f}（95%CI {_ob['ci95'][0]:+.2f}〜{_ob['ci95'][1]:+.2f}, p={_ob['p_two_sided']}）")
                        except Exception as _be:
                            print(f'⚠️ FLORES-200 のブートストラップ検定を省略: {_be}')
                        flores_summary = {
                            'n': len(_f_items),
                            'n_by_dir': _f_counts,
                            'file': os.path.basename(flores_gz),
                            'candidate': {k: v for k, v in _fc.items() if k != 'preds'},
                            'baseline': {k: v for k, v in _fb.items() if k != 'preds'},
                            'bootstrap': _f_boot,
                            'delta_overall': _f_delta,
                            'delta_by_dir': {d: (round(_fc[d] - _fb[d], 3) if _fc.get(d) is not None and _fb.get(d) is not None else None) for d in DIRS},
                            # [ColabMagi 2026-12-20] 崩壊の見張り: 平均スコアとは別に「訳が短すぎる（省略）」「繰り返し」の割合を見る
                            'omission': {'candidate': _omission_rate(_fc.get('preds'), _f_refs, _f_keys_dir),
                                         'baseline': _omission_rate(_fb.get('preds'), _f_refs, _f_keys_dir)},
                            'repetition': {'candidate': sum(1 for h in (_fc.get('preds') or []) if _has_repetition_loop(h or '')),
                                           'baseline': sum(1 for h in (_fb.get('preds') or []) if _has_repetition_loop(h or ''))},
                        }
                        print(f"✂️ [一般文] 省略（訳が正解の半分未満）: 候補 {flores_summary['omission']['candidate']['overall']:.2%} / "
                              f"本番 {flores_summary['omission']['baseline']['overall']:.2%} | 繰り返し: 候補 {flores_summary['repetition']['candidate']} / "
                              f"本番 {flores_summary['repetition']['baseline']}")
                        flores_guard_ok = (_f_delta >= float(gate.get('flores_min_delta_guard', -0.10)))
                        _blind_non_inferior = (mcnemar_blind['net_gain'] >= 0 and reg_rate <= float(gate['max_regression_rate']))
                        flores_promote_ok = (
                            _blind_non_inferior and (
                                _f_delta >= float(gate.get('flores_promote_delta_ge', 0.30))
                                or (cand_blind['critical_errs'] < base_blind['critical_errs'] and _f_delta > 0.0)
                            )
                        )
                        flores_status = 'ok'
                        print(f"🌍 [Dual-Gate FLORES-200] delta={_f_delta:+.2f} (guard_ok={flores_guard_ok}, promote_ok={flores_promote_ok}) | by_dir={flores_summary['delta_by_dir']}")
            except Exception as _fe:
                import traceback as _tb
                flores_status = f'error: {type(_fe).__name__}: {str(_fe)[:200]}'
                print('\n' + '!' * 72)
                print(f"⚠️⚠️ FLORES-200 の評価が失敗しました（ゲートは Blind のみで判定）: {_fe}")
                _tb.print_exc()
                print('!' * 72 + '\n')

            # --- [Drive 12-19 夜 準拠] Triple-Gate: 介護の正解訳つき難問 CareRef-200（chrF++） ---
            care_ref_summary = None
            care_ref_guard_ok = True
            care_ref_promote_ok = False
            try:
                _cr_items = _care_ref_rows(work_dir)
                if _cr_items:
                    _sacrebleu = _import_sacrebleu()
                    _cr_cache_path = os.path.join(work_dir, 'care_ref_cache.json')
                    _cr_cache = _read_json_safe(_cr_cache_path)
                    _cr_prompts = [_build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': _ps(x['sl'], x['src'])}) for x in _cr_items]
                    _cr_refs = [x['ref'] for x in _cr_items]
                    _cr_keys = [f"{x['sl']}->{x['tl']}" for x in _cr_items]
                    _cr_sig = _flores_items_sig([{'sl': x['sl'], 'tl': x['tl'], 'src': _ps(x['sl'], x['src']), 'ref': x['ref']} for x in _cr_items])
                    _cr_holder = {'bm': None}

                    def _eval_care_ref(adp_name: str):
                        _key = f"{adp_name}|{_adapter_sig(work_dir, adp_name)}|{_cr_sig}|{MODEL_ID}|{eval_dtype}"
                        if _key in _cr_cache and _cr_cache[_key].get('preds'):
                            return _cr_cache[_key]['preds']
                        if _cr_holder['bm'] is None:
                            _cr_holder['bm'] = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'))
                        _adp_dir = _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False)
                        _md = PeftModel.from_pretrained(_cr_holder['bm'], _adp_dir)
                        _md.eval()
                        _pr = list(_translate_batched_safe(_md, tokenizer, _cr_prompts, STOP_IDS, init_bs=init_bs, max_new_toks=256, label=f'CareRef:{adp_name}'))
                        _cr_holder['bm'] = _md.unload()
                        if hasattr(_cr_holder['bm'], 'peft_config'):
                            try:
                                delattr(_cr_holder['bm'], 'peft_config')
                            except Exception:
                                pass
                        del _md
                        if has_cuda:
                            torch.cuda.empty_cache()
                        _cr_cache[_key] = {'preds': _pr}
                        _write_json_safe(_cr_cache_path, _cr_cache)
                        return _pr
                    _crc = _eval_care_ref(cand_name)
                    _crb = _eval_care_ref(base_name)
                    _cr_holder['bm'] = None
                    gc.collect()
                    if has_cuda:
                        torch.cuda.empty_cache()
                    _cr_boot = _bootstrap_by_dir(_sacrebleu, _cr_keys, _crc, _crb, _cr_refs, DIRS,
                                                 n_boot=int(stat_cfg.get('bootstrap_samples', 1000)))
                    _cr_ob = _cr_boot['overall']
                    _cr_delta = round(float(_cr_ob['delta']), 3)

                    def _cr_score(preds):
                        out = {'overall': round(_sacrebleu.corpus_chrf(preds, [_cr_refs], word_order=2).score, 3)}
                        for d in DIRS:
                            _dp = [preds[i] for i, k in enumerate(_cr_keys) if k == d]
                            _dr = [_cr_refs[i] for i, k in enumerate(_cr_keys) if k == d]
                            out[d] = round(_sacrebleu.corpus_chrf(_dp, [_dr], word_order=2).score, 3) if _dp else None
                        return out
                    _crc_s, _crb_s = _cr_score(_crc), _cr_score(_crb)
                    care_ref_summary = {
                        'n': len(_cr_items), 'file': CARE_REF_FILE,
                        'candidate': _crc_s, 'baseline': _crb_s, 'bootstrap': _cr_boot,
                        'delta_overall': _cr_delta,
                        'delta_by_dir': {d: (round(_crc_s[d] - _crb_s[d], 3) if _crc_s.get(d) is not None and _crb_s.get(d) is not None else None) for d in DIRS},
                    }
                    care_ref_guard_ok = _care_ref_guard_ok(_cr_delta, (_cr_ob or {}).get('p_two_sided'), gate)
                    _blind_ni_cr = (mcnemar_blind['net_gain'] >= 0 and reg_rate <= float(gate['max_regression_rate']))
                    care_ref_promote_ok = _blind_ni_cr and (
                        _cr_delta >= float(gate.get('care_ref_promote_delta_ge', 0.50))
                        or (_cr_delta > 0.0 and float(_cr_ob['p_two_sided']) < 0.05)
                    )
                    try:  # 累積の低下の表示（合否には使わない）。出力ファイルを書き換える前に読む
                        _anc = _care_ref_anchor(work_dir, _cr_items, cand_name, _cr_cache,
                                                f"{base_name}|{_adapter_sig(work_dir, base_name)}|{_cr_sig}|{MODEL_ID}|{eval_dtype}")
                        if _anc:
                            _anc_b = _bootstrap_by_dir(_sacrebleu, _cr_keys, _crc, _anc['preds'], _cr_refs, DIRS,
                                                       n_boot=int(stat_cfg.get('bootstrap_samples', 1000)))
                            _anc_s = _cr_score(_anc['preds'])
                            care_ref_summary['vs_anchor'] = {
                                'label': _anc.get('label'), 'anchor': _anc_s, 'bootstrap': _anc_b,
                                'delta_overall': round(float(_anc_b['overall']['delta']), 3),
                                'delta_by_dir': {d: (round(_crc_s[d] - _anc_s[d], 3) if _crc_s.get(d) is not None and _anc_s.get(d) is not None else None) for d in DIRS}}
                            print(f"🧭 [CareRef-200 累積・参考] 固定の比較相手（{_anc.get('label')}）との差 {care_ref_summary['vs_anchor']['delta_overall']:+.2f} "
                                  f"(p={_anc_b['overall']['p_two_sided']}) | by_dir={care_ref_summary['vs_anchor']['delta_by_dir']}")
                    except Exception as _ance:
                        print(f'ℹ️ CareRef-200 の累積比較は省略: {type(_ance).__name__}: {_ance}')
                    with open(os.path.join(work_dir, f'stat_eval_care_ref_outputs_{cand_name}.json'), 'w', encoding='utf-8') as _fcr:
                        json.dump({'candidate': cand_name, 'baseline': base_name, 'prompt_form': _PROMPT['form'], 'summary': care_ref_summary,
                                   'items': [dict(x, cand=_crc[i], base=_crb[i]) for i, x in enumerate(_cr_items)]},
                                  _fcr, ensure_ascii=False, indent=2)
                    print(f"🏥 [Triple-Gate CareRef-200] delta={_cr_delta:+.2f} (95%CI {_cr_ob['ci95'][0]:+.2f}〜{_cr_ob['ci95'][1]:+.2f}, "
                          f"p={_cr_ob['p_two_sided']}, guard_ok={care_ref_guard_ok}, promote_ok={care_ref_promote_ok}) | by_dir={care_ref_summary['delta_by_dir']}")
            except Exception as _cre:
                print(f'⚠️ CareRef-200 の評価を省略（ゲートは Blind・FLORES で判定）: {type(_cre).__name__}: {_cre}')

            # --- [Drive v4 準拠] Quad-Gate: 用語集つき 50 問（Glossary-50）。用語集の訳語を訳文に使えたか（候補が基準以上）---
            glossary_summary = None
            glossary_guard_ok = True
            try:
                _g50_items = _glossary50_rows(work_dir, pipe)
                if _g50_items:
                    _g50_cache_path = os.path.join(work_dir, 'glossary50_cache.json')
                    _g50_cache = _read_json_safe(_g50_cache_path)
                    _g50_prompts = [_build_pfml3_prefix({'source': _ps(x['sl'], x['src']), 'src_lang': x['sl'], 'tgt_lang': x['tl'], 'glossary': x.get('glossary', [])},
                                                        drop_glossary=False) for x in _g50_items]
                    _g50_sig = _flores_items_sig([{'sl': x['sl'], 'tl': x['tl'], 'src': _ps(x['sl'], x['src']), 'ref': x.get('expected_term', '')} for x in _g50_items])
                    _g50_holder = {'bm': None}

                    def _eval_g50(adp_name: str):
                        _key = f"{adp_name}|{_adapter_sig(work_dir, adp_name)}|{_g50_sig}|{MODEL_ID}|{eval_dtype}"
                        if _key in _g50_cache and _g50_cache[_key].get('preds'):
                            return _g50_cache[_key]['preds']
                        if _g50_holder['bm'] is None:
                            _g50_holder['bm'] = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'))
                        _adp_dir = _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False)
                        _md = PeftModel.from_pretrained(_g50_holder['bm'], _adp_dir)
                        _md.eval()
                        _pr = list(_translate_batched_safe(_md, tokenizer, _g50_prompts, STOP_IDS, init_bs=init_bs, max_new_toks=128, label=f'Glossary50:{adp_name}'))
                        _g50_holder['bm'] = _md.unload()
                        if hasattr(_g50_holder['bm'], 'peft_config'):
                            try:
                                delattr(_g50_holder['bm'], 'peft_config')
                            except Exception:
                                pass
                        del _md
                        if has_cuda:
                            torch.cuda.empty_cache()
                        _g50_cache[_key] = {'preds': _pr}
                        _write_json_safe(_g50_cache_path, _g50_cache)
                        return _pr
                    _g50c = _eval_g50(cand_name)
                    _g50b = _eval_g50(base_name) if (compare_baseline and base_name) else None
                    _g50_holder['bm'] = None
                    gc.collect()
                    if has_cuda:
                        torch.cuda.empty_cache()
                    glossary_summary = _glossary50_score(_g50_items, _g50c, _g50b, float(gate.get('glossary_eval_min_pass_rate', 0.90)))
                    glossary_guard_ok = glossary_summary['guard_ok']
                    print(f"📖 [Quad-Gate Glossary-50] 候補 {glossary_summary['hits']}/{glossary_summary['n']} "
                          f"({glossary_summary['pass_rate'] * 100:.1f}%, 基準 {glossary_summary['min_required'] * 100:.0f}%, guard_ok={glossary_guard_ok})"
                          + (f" | 現行 {glossary_summary['baseline_hits']}/{glossary_summary['n']}" if _g50b is not None else '')
                          + f" | by_dir={glossary_summary['by_dir']}")
            except Exception as _ge:
                print(f'⚠️ Glossary-50 の評価を省略: {type(_ge).__name__}: {_ge}')

            # --- [Drive v4 準拠] Penta-Gate: 現場回帰ベンチ FieldReg-48（合格率が基準以上・現行より減らない）---
            field_regression_summary = None
            field_reg_guard_ok = True
            try:
                _fr_items = _field_reg_rows(work_dir, pipe)
                if _fr_items:
                    _fr_cache_path = os.path.join(work_dir, 'field_reg_cache.json')
                    _fr_cache = _read_json_safe(_fr_cache_path)
                    _fr_prompts = [_build_pfml3_prefix({'source': _ps(x['sl'], x['src']), 'src_lang': x['sl'], 'tgt_lang': x['tl'], 'glossary': x['glossary']},
                                                       drop_glossary=not x['glossary']) for x in _fr_items]
                    _fr_sig = _flores_items_sig([{'sl': x['sl'], 'tl': x['tl'], 'src': _ps(x['sl'], x['src']), 'ref': json.dumps(x['glossary'], ensure_ascii=False)} for x in _fr_items])
                    _fr_holder = {'bm': None}

                    def _eval_fr(adp_name: str):
                        _key = f"{adp_name}|{_adapter_sig(work_dir, adp_name)}|{_fr_sig}|{MODEL_ID}|{eval_dtype}"
                        if _key in _fr_cache and _fr_cache[_key].get('preds'):
                            return _fr_cache[_key]['preds']
                        if _fr_holder['bm'] is None:
                            _fr_holder['bm'] = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'))
                        _adp_dir = _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False)
                        _md = PeftModel.from_pretrained(_fr_holder['bm'], _adp_dir)
                        _md.eval()
                        _pr = list(_translate_batched_safe(_md, tokenizer, _fr_prompts, STOP_IDS, init_bs=init_bs, max_new_toks=128, label=f'FieldReg48:{adp_name}'))
                        _fr_holder['bm'] = _md.unload()
                        if hasattr(_fr_holder['bm'], 'peft_config'):
                            try:
                                delattr(_fr_holder['bm'], 'peft_config')
                            except Exception:
                                pass
                        del _md
                        if has_cuda:
                            torch.cuda.empty_cache()
                        _fr_cache[_key] = {'preds': _pr}
                        _write_json_safe(_fr_cache_path, _fr_cache)
                        return _pr
                    _frc = _eval_fr(cand_name)
                    _frb = _eval_fr(base_name) if (compare_baseline and base_name) else None
                    _fr_holder['bm'] = None
                    gc.collect()
                    if has_cuda:
                        torch.cuda.empty_cache()
                    field_regression_summary = _field_reg_score(_fr_items, _frc, _frb, float(gate.get('field_regression_min_pass_rate', 0.90)),
                                                                bool(gate.get('field_regression_forbid_baseline_regression', True)),
                                                                bool(gate.get('field_regression_min_relative_to_baseline', True)))
                    field_reg_guard_ok = field_regression_summary['guard_ok']
                    print(f"🩺 [Penta-Gate FieldReg-48] 候補 {field_regression_summary['hits']}/{field_regression_summary['n']} "
                          f"({field_regression_summary['pass_rate'] * 100:.1f}%, 基準 {field_regression_summary['min_required'] * 100:.0f}%・現行から減らない, guard_ok={field_reg_guard_ok})"
                          + (f" | 現行 {field_regression_summary['baseline_hits']}/{field_regression_summary['n']}" if _frb is not None else '')
                          + f" | by_cat={field_regression_summary['by_category']}")
                    for _ff in field_regression_summary['failures'][:15]:
                        print(f"   ❌ [{_ff['id']}][{_ff['category']}][{_ff['dir']}] {_ff['src']} → {_ff['pred']} {_ff['reasons']}")
            except Exception as _fre:
                print(f'⚠️ FieldReg-48 の評価を省略: {type(_fre).__name__}: {_fre}')

            # --- [ColabMagi 2026-12-21 ユーザー依頼] 弱点評価（本番の弱い分野）: 本番と候補の点を分野別に出す。昇格の条件には入れない ---
            weak_area_summary = None
            try:
                _wa_items = _weak_area_rows(work_dir, pipe)
                if _wa_items:
                    _wa_cache_path = os.path.join(work_dir, 'weak_area_cache.json')
                    _wa_cache = _read_json_safe(_wa_cache_path)
                    _wa_prompts = [_build_pfml3_prefix({'source': _ps(x['sl'], x['src']), 'src_lang': x['sl'], 'tgt_lang': x['tl'], 'glossary': x['glossary']},
                                                       drop_glossary=not x['glossary']) for x in _wa_items]
                    _wa_sig = _flores_items_sig([{'sl': x['sl'], 'tl': x['tl'], 'src': _ps(x['sl'], x['src']), 'ref': ''} for x in _wa_items])

                    def _eval_wa(adp_name: str):
                        _key = f"{adp_name}|{_adapter_sig(work_dir, adp_name)}|{_wa_sig}|{MODEL_ID}|{eval_dtype}"
                        if _key in _wa_cache and _wa_cache[_key].get('preds'):
                            return _wa_cache[_key]['preds']
                        _bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'))
                        _adp_dir = _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False)
                        _md = PeftModel.from_pretrained(_bm, _adp_dir)
                        _md.eval()
                        _pr = list(_translate_batched_safe(_md, tokenizer, _wa_prompts, STOP_IDS, init_bs=init_bs, max_new_toks=128, label=f'WeakArea:{adp_name}'))
                        del _md, _bm
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                        _wa_cache[_key] = {'preds': _pr}
                        _write_json_safe(_wa_cache_path, _wa_cache)
                        return _pr
                    _wac = _eval_wa(cand_name)
                    _wab = _eval_wa(base_name) if (compare_baseline and base_name) else None
                    weak_area_summary = _field_reg_score(_wa_items, _wac, _wab, 0.0, False, False)
                    if _wab is not None:
                        _wb = _field_reg_score(_wa_items, _wab, None, 0.0, False, False)
                        weak_area_summary['baseline_by_category'] = _wb['by_category']
                        weak_area_summary['baseline_by_dir'] = _wb['by_dir']
                        weak_area_summary['baseline_failures'] = _wb['failures']
                    weak_area_summary.pop('guard_ok', None)
                    with open(os.path.join(work_dir, f'stat_eval_weak_area_{cand_name}.json'), 'w', encoding='utf-8') as _fwa:
                        json.dump(dict(weak_area_summary, items=[{'id': x.get('id'), 'category': x.get('category'), 'dir': x['direction'], 'cand': c,
                                                                  'base': (_wab[i] if _wab is not None else None)}
                                                                 for i, (x, c) in enumerate(zip(_wa_items, _wac))]), _fwa, ensure_ascii=False, indent=1)
                    print(f"🧗 [弱点評価 {weak_area_summary['n']} 問・参考] 候補 {weak_area_summary['hits']}/{weak_area_summary['n']} ({weak_area_summary['pass_rate'] * 100:.1f}%)"
                          + (f" | 本番 {weak_area_summary['baseline_hits']}/{weak_area_summary['n']} ({weak_area_summary['baseline_pass_rate'] * 100:.1f}%)" if _wab is not None else '')
                          + f" | 分野別 候補 {weak_area_summary['by_category']}"
                          + (f" / 本番 {weak_area_summary['baseline_by_category']}" if _wab is not None else ''))
            except Exception as _wae:
                print(f'⚠️ 弱点評価を省略: {type(_wae).__name__}: {_wae}')

            # --- [ColabMagi 2026-12-25 ユーザー指示] 主な判定の新しい問題: 本番が間違える問題をいくつ直し、正解した問題をいくつ壊したか ---
            # 規則 new_main.enabled が true のとき、合否はこれで決め、今までの Blind は致命エラーの確認だけに使う。文と訳は表示しない
            new_main_summary, _nm_cfg = None, gate.get('new_main') or {}
            try:
                _nm_items = _new_main_rows(work_dir)
                if _nm_items and (_nm_cfg.get('enabled') or _nm_cfg.get('show')):
                    _NM = _import_beside('new_main')
                    _nm_cache_path = os.path.join(work_dir, 'new_main_cache.json')
                    _nm_cache = _read_json_safe(_nm_cache_path)
                    _nm_prompts = [_build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': _ps(x['sl'], x['src'])}) for x in _nm_items]
                    _nm_sig = _flores_items_sig([{'sl': x['sl'], 'tl': x['tl'], 'src': _ps(x['sl'], x['src']), 'ref': ''} for x in _nm_items])

                    def _eval_nm(adp_name: str):
                        _key = f"{adp_name}|{_adapter_sig(work_dir, adp_name)}|{_nm_sig}|{MODEL_ID}|{eval_dtype}"
                        if _key in _nm_cache and _nm_cache[_key].get('preds'):
                            return _nm_cache[_key]['preds']
                        _bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'))
                        _md = PeftModel.from_pretrained(_bm, _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False))
                        _md.eval()
                        _pr = list(_translate_batched_safe(_md, tokenizer, _nm_prompts, STOP_IDS, init_bs=init_bs, max_new_toks=192, label=f'NewMain:{adp_name}'))
                        del _md, _bm
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                        _nm_cache[_key] = {'preds': _pr}
                        _write_json_safe(_nm_cache_path, _nm_cache)
                        return _pr
                    new_main_summary = _NM.verdict(_nm_items, _eval_nm(cand_name), _eval_nm(base_name), float(gate['require_p_lt']))
                    print(f"🎯 [新しい主な問題 {new_main_summary['n']} 問] 直した {new_main_summary['fixed']} / 本番の誤り {new_main_summary['base_wrong']}、"
                          f"壊した {new_main_summary['broken']} / 本番の正解 {new_main_summary['base_right']}、差 {new_main_summary['net']:+d} (p={new_main_summary['p']}, ok={new_main_summary['ok']})")
            except Exception as _nme:
                new_main_summary = None
                print(f'⚠️ 新しい主な問題の評価ができません: {type(_nme).__name__}: {_nme}')

            # --- [ColabMagi 2026-12-22] まっさらな問題（参考表示だけ・昇格の条件に入れない）: 対訳を作る側が読んでいない文での候補と本番の差 ---
            # 文と訳は表示しない。結果のファイルにも集計だけを残す
            fresh_summary, _fj_part = None, None
            try:
                _fj_items = _fresh_judge_rows(work_dir)
                if _fj_items and compare_baseline and base_name:
                    _fj_cache_path = os.path.join(work_dir, FRESH_JUDGE_CACHE_FILE)
                    _fj_cache = _read_json_safe(_fj_cache_path)
                    _fj_prompts = [_build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': _ps(x['sl'], x['src'])}) for x in _fj_items]
                    _fj_sig = _flores_items_sig([{'sl': x['sl'], 'tl': x['tl'], 'src': _ps(x['sl'], x['src']), 'ref': x.get('ref') or ''} for x in _fj_items])

                    def _eval_fj(adp_name: str):
                        _key = f"{adp_name}|{_adapter_sig(work_dir, adp_name)}|{_fj_sig}|{MODEL_ID}|{eval_dtype}"
                        if _key in _fj_cache and _fj_cache[_key].get('preds'):
                            return _fj_cache[_key]['preds']
                        _bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype, device_map=({'': 0} if has_cuda else 'cpu'))
                        _adp_dir = _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False)
                        _md = PeftModel.from_pretrained(_bm, _adp_dir)
                        _md.eval()
                        _pr = list(_translate_batched_safe(_md, tokenizer, _fj_prompts, STOP_IDS, init_bs=init_bs, max_new_toks=192, label=f'Fresh:{adp_name}'))
                        del _md, _bm
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                        _fj_cache[_key] = {'preds': _pr}
                        _write_json_safe(_fj_cache_path, _fj_cache)
                        return _pr
                    _fjc, _fjb = _eval_fj(cand_name), _eval_fj(base_name)
                    _fj_part = (_fj_items, _fjc, _fjb)
                    fresh_summary = _fresh_judge_chrf(_import_sacrebleu(), _fj_items, _fjc, _fjb, DIRS, int(stat_cfg.get('bootstrap_samples', 1000)))
                    print(f"🆕 [まっさらな問題 {len(_fj_items)}問・参考] chrF++ 候補−本番 {fresh_summary['delta_overall']:+.2f} (p={fresh_summary['p_two_sided']}, "
                          f"正解訳つき {fresh_summary['n_ref']}問) | by_dir={fresh_summary['delta_by_dir']}")
            except Exception as _fje:
                print(f'ℹ️ まっさらな問題の評価は省略: {type(_fje).__name__}: {_fje}')

            # --- [ColabMagi 2026-12-20 ユーザー選択] 意味の近さ: COMET（参照訳つき）と判定役 LLM（訳が違う問題の一対比較）---
            # どちらも「本番より有意に悪い」なら昇格しない。動かなかったときは止めずに「未測定」として記録する。
            semantic_summary = None
            semantic_ok = True
            if (gate.get('semantic') or {}).get('enabled', True) and (has_cuda or os.environ.get('MAGI_SEMANTIC_CPU') == '1'):
                try:
                    _sem_fl = None
                    if flores_status == 'ok' and locals().get('_fc') and locals().get('_fb'):
                        _sem_fl = (_f_items, _fc['preds'], _fb['preds'])
                    _sem_cr = (_cr_items, _crc, _crb) if care_ref_summary else None
                    _sem_bl = (items, cand_sc['gens'], base_sc['gens'], cand_sc['per_pass'], base_sc['per_pass'], blind_indices)
                    _sem_spec = _semantic_spec(gate, _sem_fl, _sem_cr, _sem_bl, fresh=_fj_part)
                    _sem_sets_txt = ', '.join('%s %d問' % (k, len(v['src'])) for k, v in _sem_spec['comet_sets'].items())
                    print(f"🧠 [COMET・判定役] COMET {_sem_sets_txt} / 判定役 {len(_sem_spec['judge_items'])}問（候補と本番の訳が違う問題）")
                    _t_sem = time.time()
                    _sem_res = _run_semantic_eval(work_dir, _sem_spec, int((gate.get('semantic') or {}).get('timeout_s', 3600)))
                    _sem_g = _semantic_guards(_sem_res, gate)
                    semantic_ok = _sem_g['ok']
                    semantic_summary = {'comet': _sem_res.get('comet'), 'judge': {k: v for k, v in (_sem_res.get('judge') or {}).items() if k != 'items'} or None,
                                        'errors': _sem_res.get('errors'), 'guard': _sem_g, 'sec': round(time.time() - _t_sem, 1)}
                    with open(os.path.join(work_dir, f'stat_eval_semantic_{cand_name}.json'), 'w', encoding='utf-8') as _fse:
                        json.dump(dict(semantic_summary, judge_items=(_sem_res.get('judge') or {}).get('items')), _fse, ensure_ascii=False, indent=2)
                    print(f"🧠 [COMET・判定役] guard_ok={semantic_ok} {' / '.join(_sem_g['fails'] + _sem_g['notes'])} ({semantic_summary['sec']}s)")
                    if fresh_summary is not None:
                        fresh_summary['semantic'] = _sem_res.get('ref')
                except Exception as _sme:
                    import traceback as _tb
                    _tb.print_exc()
                    print(f'⚠️ COMET・判定役の評価を省略（未測定・判定は止めない）: {type(_sme).__name__}: {_sme}')
                    if os.environ.get('MAGI_SEMANTIC_REQUIRED') == '1':
                        semantic_ok = False
                        print('⛔ この環境（Colab）では未測定のまま合格にしません → Kaggle での再判定に回します')

            if fresh_summary is not None:  # 参考表示の集計（文と訳は入れない）
                semantic_summary = semantic_summary if semantic_summary is None else dict(semantic_summary, fresh=fresh_summary)
                with open(os.path.join(work_dir, f'stat_eval_fresh_{cand_name}.json'), 'w', encoding='utf-8') as _ffj:
                    json.dump(fresh_summary, _ffj, ensure_ascii=False, indent=1)

            # [ColabMagi 2026-12-20] 非劣性ゲート（rules non_inferiority.enabled）: Blind は両者 99% 台で「有意な改善」が出にくいので、
            # 「どの物差しでも有意に悪くない」＋「どこかで勝つ」でも昇格候補にする。昇格そのものは今までどおり人の承認が要る
            ni_cfg = gate.get('non_inferiority') or {}
            ni_ok, ni_info = False, None
            if ni_cfg.get('enabled', False):
                ni_info = _non_inferiority_check(mcnemar_blind, reg_rate, gate, ni_cfg, cand_blind['critical_errs'],
                                                 base_blind['critical_errs'], flores_summary, care_ref_summary)
                ni_ok = ni_info['ok']
                print(f"⚖️ [非劣性ゲート] ok={ni_ok} | {ni_info['why']}")
                if ni_ok:  # 非劣性では「有意に悪くない」が劣化ガードの代わり
                    flores_guard_ok = care_ref_guard_ok = True
            # [ColabMagi 2026-12-21 ユーザー選択] 「統計的に有意な改善」の道（一般文 chrF++ と COMET がともに有意に上・Blind 非劣化）
            sg_info = _significant_gain_check(gate, mcnemar_blind, reg_rate, flores_summary, semantic_summary)
            sg_ok = sg_info['ok']
            if sg_info.get('enabled'):
                print(f"📈 [有意な改善の道] ok={sg_ok} | {sg_info['why']}")
            _nm_text = ''
            if _nm_cfg.get('enabled'):  # 新しい問題だけで合否を決める（測れなければ不合格）。ほかの検査は「悪くなっていないか」の条件として残る
                stat_ok = bool(new_main_summary and new_main_summary['ok'])
                dir_ok, sig_reg_dirs = True, []
                flores_promote_ok = care_ref_promote_ok = ni_ok = False
                sg_ok, sg_info, ni_info = False, {'ok': False, 'why': '', 'enabled': False}, None
                _nm_text = ('新しい主な問題を測れていない' if not new_main_summary else
                            f"新しい主な問題 直した{new_main_summary['fixed']}−壊した{new_main_summary['broken']}={new_main_summary['net']:+d}, p={new_main_summary['p']}"
                            + (f", 有意に悪い方向{new_main_summary['worse_dirs']}" if new_main_summary['worse_dirs'] else ''))
            if (stat_ok or flores_promote_ok or care_ref_promote_ok or ni_ok or sg_ok) and dir_ok and crit_ok and fresh_ok and flores_guard_ok and care_ref_guard_ok and glossary_guard_ok and field_reg_guard_ok and semantic_ok:
                if os.path.exists(latest_gguf):
                    if not os.path.exists(backup_gguf):
                        shutil.copy2(latest_gguf, backup_gguf)
                    ts_bak = time.strftime('%Y%m%d_%H%M%S', time.gmtime())
                    prev_prod_bak = os.path.join(work_dir, f'personal_lora_prev_prod_backup_{ts_bak}.gguf')
                    shutil.copy2(latest_gguf, prev_prod_bak)
                    print(f'🛡️ 昇格前の現行本番GGUFを世代バックアップ保存: {prev_prod_bak}')
                shutil.copy2(stage_gguf, latest_gguf)
                # Snapshot promoted adapter as adapter_production_current for future apples-to-apples comparisons
                cand_dir_drv = os.path.join(work_dir, cand_name)
                prod_cur_dir = os.path.join(work_dir, 'adapter_production_current')
                if os.path.isdir(cand_dir_drv):
                    if os.path.exists(prod_cur_dir):
                        shutil.rmtree(prod_cur_dir)
                    shutil.copytree(cand_dir_drv, prod_cur_dir)
                    print(f'💾 次回比較用の現行本番アダプターを更新: {prod_cur_dir}')
                promoted = True
                _fl_tag = f", FLORES chrF++ {flores_summary['delta_overall']:+.2f}" if flores_summary else ""
                _via = "Blind統計有意改善" if stat_ok else ("Dual-Gate(Blind非劣化+FLORES改善)" if flores_promote_ok else (
                    "Triple-Gate(Blind非劣化+CareRef200改善)" if care_ref_promote_ok else (
                        f"有意な改善({sg_info['why']})" if sg_ok else f"非劣性ゲート({ni_info['why']})")))
                promo_reason = (f"{_nm_text}, 致命エラー{cand_blind['critical_errs']}<=base{base_blind['critical_errs']}{_fl_tag} → personal_lora.gguf 本番昇格" if _nm_text else
                    f"{_via} (p={mcnemar_blind['p_exact']}, 純増{mcnemar_blind['net_gain']:+d}, "
                    f"退行率{reg_rate*100:.2f}%, 致命エラー{cand_blind['critical_errs']}<=base{base_blind['critical_errs']}{_fl_tag}) → personal_lora.gguf 本番昇格"
                )
            else:
                fails = []
                if _nm_text and not stat_ok:
                    fails.append(_nm_text)
                elif not (stat_ok or flores_promote_ok or care_ref_promote_ok or sg_ok):
                    fails.append(f"統計基準未達(p={mcnemar_blind['p_exact']}, 純増{mcnemar_blind['net_gain']:+d}, 退行率{reg_rate*100:.2f}%)" + (f" / 非劣性も不可({ni_info['why']})" if ni_info else '')
                                 + (f" / 有意な改善も不可({sg_info['why']})" if sg_info.get('enabled') else ''))
                if not dir_ok:
                    fails.append(f"方向別有意劣化検知({sig_reg_dirs})")
                if not crit_ok:
                    fails.append(f"致命エラー増加({cand_blind['critical_errs']}>{base_blind['critical_errs']})")
                if not fresh_ok:
                    fails.append('GGUF未生成またはアダプターより古い（セル4を再実行してください）')
                if not flores_guard_ok and flores_summary:
                    fails.append(f"FLORES-200 chrF++ 劣化検知({flores_summary['delta_overall']:+.2f})")
                if not care_ref_guard_ok and care_ref_summary:
                    fails.append(f"CareRef-200 chrF++ 劣化検知({care_ref_summary['delta_overall']:+.2f})")
                if not glossary_guard_ok and glossary_summary:
                    fails.append(f"Glossary-50 用語集の訳語使用率不足({glossary_summary['hits']}/{glossary_summary['n']} < {glossary_summary['min_required'] * 100:.0f}%)")
                if not field_reg_guard_ok and field_regression_summary:
                    _frbt = f" / 現行{field_regression_summary['baseline_hits']}" if field_regression_summary.get('baseline_hits') is not None else ''
                    fails.append(f"FieldReg-48 現場回帰未達({field_regression_summary['hits']}/{field_regression_summary['n']}={field_regression_summary['pass_rate'] * 100:.1f}%{_frbt})")
                if not semantic_ok and semantic_summary:
                    fails.extend(semantic_summary['guard']['fails'])
                promo_reason = '昇格見送り: ' + ' / '.join(fails) + ' → personal_lora.gguf を安全保護'

    # [ColabMagi 2026-12-19] 介護分野の正解訳つき評価: Blind のうち正解訳(ref)がある問題で chrF++ を比べる（判定には使わない）
    care_ref = None
    try:
        _ref_idx = [i for i in blind_indices if items[i].get('ref')]
        if _ref_idx and base_sc:
            _sb = _import_sacrebleu()
            _rk = [f"{items[i]['sl']}->{items[i]['tl']}" for i in _ref_idx]
            _rr = [items[i]['ref'] for i in _ref_idx]
            _rc = [cand_sc['gens'][i] or '' for i in _ref_idx]
            _rb = [base_sc['gens'][i] or '' for i in _ref_idx]
            care_ref = {'n': len(_ref_idx), 'n_by_dir': dict(collections.Counter(_rk)),
                        'candidate': round(_sb.corpus_chrf(_rc, [_rr], word_order=2).score, 3),
                        'baseline': round(_sb.corpus_chrf(_rb, [_rr], word_order=2).score, 3),
                        'bootstrap': _bootstrap_by_dir(_sb, _rk, _rc, _rb, _rr, DIRS,
                                                       n_boot=int(stat_cfg.get('bootstrap_samples', 1000)))}
            _ob = care_ref['bootstrap']['overall']
            print(f"📊 [介護・正解訳つき {care_ref['n']}問] chrF++ 新 {care_ref['candidate']:.2f} / 現行 {care_ref['baseline']:.2f} "
                  f"差 {_ob['delta']:+.2f}（95%CI {_ob['ci95'][0]:+.2f}〜{_ob['ci95'][1]:+.2f}, p={_ob['p_two_sided']}）")
    except Exception as _ce:
        print(f'⚠️ 介護・正解訳つき評価を省略: {type(_ce).__name__}: {_ce}')

    report_json = {
        'benchmark': bench['version'],
        'total_items': len(items),
        'blind_items': len(blind_indices),
        'dev_items': len(dev_indices),
        'candidate': cand_name,
        'baseline': base_name,
        'candidate_overall': cand_all,
        'candidate_blind': cand_blind,
        'candidate_dev': cand_dev,
        'candidate_error_counts': cand_sc['error_counts'],
        'candidate_semantic_domains': cand_sc['semantic_domain_counts'],
        'baseline_blind': base_blind,
        'baseline_error_counts': (base_sc['error_counts'] if base_sc else None),
        'baseline_semantic_domains': (base_sc['semantic_domain_counts'] if base_sc else None),
        'mcnemar_blind': mcnemar_blind,
        'mcnemar_blind_by_direction': mcnemar_blind_by_dir,
        'promoted': promoted,
        'promotion_reason': promo_reason,
        'new_main': new_main_summary if compare_baseline and base_name else None,
        'flores_200_devtest': flores_summary if compare_baseline and base_name else None,
        'care_ref_200': care_ref_summary if compare_baseline and base_name else None,
        'glossary_50': locals().get('glossary_summary'),
        'field_regression_48': locals().get('field_regression_summary'),
        'semantic': locals().get('semantic_summary'),
        'flores_status': (flores_status if compare_baseline and base_name else 'no_baseline'),
        'care_ref_chrf': care_ref,
    }
    # [ColabMagi 2026-12-18] 落ちた問題の中身（両モデルの訳と理由）を残す。次の改善の当たりを付けるため（作業フォルダ内のみ・非公開）
    try:
        _fail_rows = []
        for i, it in enumerate(items):
            c_ok = cand_sc['per_pass'][i]
            b_ok = base_sc['per_pass'][i] if base_sc else True
            if c_ok and b_ok:
                continue
            _fail_rows.append({
                'idx': i, 'set': ('dev' if it['category'] in dev_cats else 'blind'), 'dir': f"{it['sl']}->{it['tl']}",
                'category': it['category'], 'src': it['src'],
                'cand': cand_sc['gens'][i], 'cand_errs': cand_sc['per_errs'][i], 'cand_crit': cand_sc['per_crit'][i],
                'base': (base_sc['gens'][i] if base_sc else None), 'base_errs': (base_sc['per_errs'][i] if base_sc else None),
                'base_crit': (base_sc['per_crit'][i] if base_sc else None),
                'change': ('improved' if (c_ok and not b_ok) else 'regressed' if (b_ok and not c_ok) else 'both_fail'),
            })
        _fail_out = os.path.join(work_dir, pipe['stat_eval_report_json'].replace('.json', '_failures.json'))
        with open(_fail_out, 'w', encoding='utf-8') as f:
            json.dump({'candidate': cand_name, 'baseline': base_name, 'rows': _fail_rows}, f, ensure_ascii=False, indent=1)
        print(f'🗂 落ちた問題の一覧を保存: {_fail_out}（{len(_fail_rows)}件）')
    except Exception as _fx:
        print(f'⚠️ 落ちた問題の一覧を保存できませんでした: {_fx}')
    json_out = os.path.join(work_dir, pipe['stat_eval_report_json'])
    with open(json_out, 'w', encoding='utf-8') as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)

    md_lines = [
        f'# 2,000問 統計学的ベンチマーク検証レポート ({cand_name})',
        '',
        f"- **対象ベンチマーク**: `{bench['version']}`（全 {len(items)}問 ＝ 完全ブラインド **{len(blind_indices)}問** ＋ Dev {len(dev_indices)}問）",
        f"- **新モデル ({cand_name}) 完全ブラインド合格率**: **{cand_blind['pass_rate']}%** (95%CI: {cand_blind['ci95'][0]}% 〜 {cand_blind['ci95'][1]}%, {cand_blind['pass']}/{cand_blind['n']})",
    ]
    if base_blind and mcnemar_blind:
        md_lines.extend([
            f"- **現行本番 ({base_name}) 完全ブラインド合格率**: **{base_blind['pass_rate']}%** (95%CI: {base_blind['ci95'][0]}% 〜 {base_blind['ci95'][1]}%, {base_blind['pass']}/{base_blind['n']})",
            f"- **McNemar 正確検定 (完全ブラインド {len(blind_indices)}問)**: 改善 `+{mcnemar_blind['c_improved']}件` / 退行 `-{mcnemar_blind['b_regressed']}件` (純増 `{mcnemar_blind['net_gain']:+d}件`) | `p = {mcnemar_blind['p_exact']}` (**{mcnemar_blind['sig']}**)",
            f"- **安全・致命エラー比較 (empty/special_tok/禁止文反転, Blind {len(blind_indices)}問)**: 新モデル `{cand_blind['critical_errs']}件` vs 現行 `{base_blind['critical_errs']}件`",
            f"- **本番昇格ゲート判定**: {promo_reason}",
            f"- **不合格の内訳（全2000問）**: 新モデル `{cand_sc['error_counts']}` / 現行 `{base_sc['error_counts']}`",
        ])
    md_lines.extend([
        '',
        '## 方向別 完全ブラインド成績（全列 Blind 1,841問基準で統一）',
        '| 方向 | 新モデル Blind (95%CI) | 現行本番 Blind | 改善 / 退行 | McNemar p値 |',
        '|---|---|---|---|---|',
    ])
    for d in DIRS:
        cd = cand_blind['by_direction'][d]
        bd = base_blind['by_direction'][d] if base_blind else None
        mc = mcnemar_blind_by_dir.get(d)
        b_str = f"{bd['pass_rate']}%" if bd else '-'
        mc_g = f"+{mc['c_improved']} / -{mc['b_regressed']}" if mc else '-'
        mc_p = f"{mc['p_exact']} ({mc['sig']})" if mc else '-'
        md_lines.append(f"| {d} | {cd['pass_rate']}% ({cd['ci95'][0]}–{cd['ci95'][1]}%) | {b_str} | {mc_g} | {mc_p} |")

    _fl = report_json.get('flores_200_devtest')
    _crs = report_json.get('care_ref_200')
    if _crs:
        md_lines.extend(['', f"## 介護の正解訳つき難問 CareRef-200（chrF++, {_crs['n']}問, Triple-Gate）",
                         f"- 新 {_crs['candidate']['overall']:.2f} / 現行 {_crs['baseline']['overall']:.2f} / 差 {_crs['delta_overall']:+.2f}"]
                        + _bootstrap_md(_crs['bootstrap'], DIRS))
    _g50s = report_json.get('glossary_50')
    if _g50s:
        md_lines.extend(['', f"## 用語集つき 50 問 Glossary-50（Quad-Gate, 基準 {_g50s['min_required'] * 100:.0f}%）",
                         f"- 新 {_g50s['hits']}/{_g50s['n']}（{_g50s['pass_rate'] * 100:.1f}%）"
                         + (f" / 現行 {_g50s['baseline_hits']}/{_g50s['n']}" if 'baseline_hits' in _g50s else '')
                         + f" / 方向別 {_g50s['by_dir']} / 外した問題 {_g50s.get('missed')}"])
    _frs = report_json.get('field_regression_48')
    if _frs:
        md_lines.extend(['', f"## 現場回帰 FieldReg-48（Penta-Gate, 基準 {_frs['min_required'] * 100:.0f}%・現行から減らない）",
                         f"- 新 {_frs['hits']}/{_frs['n']}（{_frs['pass_rate'] * 100:.1f}%）"
                         + (f" / 現行 {_frs['baseline_hits']}/{_frs['n']}（差 {_frs['delta_hits']:+d}）" if _frs.get('baseline_hits') is not None else '')
                         + f" / 分類別 {_frs['by_category']} / 方向別 {_frs['by_dir']}"])
        for _ff in _frs.get('failures') or []:
            md_lines.append(f"  - ❌ [{_ff['id']}][{_ff['category']}][{_ff['dir']}] {_ff['src']} → {_ff['pred']} {_ff['reasons']}")
    _sem = report_json.get('semantic')
    if _sem:
        md_lines.extend(['', '## 意味の近さ（COMET・判定役 LLM。本番より有意に悪ければ昇格しない）',
                         f"- 判定: {'OK' if _sem['guard']['ok'] else '不可'} {' / '.join(_sem['guard']['fails'] + _sem['guard']['notes'])}"])
        for _k, _v in (_sem.get('comet') or {}).items():
            md_lines.append(f"- COMET {_k}（{_v['n']}問）: 新 {_v['candidate']:.4f} / 現行 {_v['baseline']:.4f} / 差 {_v['delta']:+.4f}"
                            f"（95%CI {_v['ci95'][0]:+.4f}〜{_v['ci95'][1]:+.4f}, p={_v['p_two_sided']}）"
                            + ' / 方向別 ' + ', '.join('%s %+.4f' % (d, x['delta']) for d, x in (_v.get('by_dir') or {}).items()))
        _jj = _sem.get('judge')
        if _jj:
            _ra = _jj.get('rule_agreement') or {}
            md_lines.append(f"- 判定役 {_jj['model']}（訳が違う {_jj['n']}問）: 新の勝ち {_jj['wins']} / 現行の勝ち {_jj['losses']} / 引き分け {_jj['ties']}"
                            f"（符号検定 p={_jj['p_sign']}） / ルール判定と一致 {_ra.get('agree')}/{(_ra.get('agree') or 0) + (_ra.get('disagree') or 0)}"
                            + ' / 方向別 ' + ', '.join('%s +%d/-%d' % (d, x['wins'], x['losses']) for d, x in (_jj.get('by_dir') or {}).items()))
        if _sem.get('errors'):
            md_lines.append(f"- 測れなかったもの: {_sem['errors']}")
    md_lines.extend(['', f"## 外部 FLORES-200 devtest（chrF++） — 状態: `{report_json.get('flores_status', 'not_run')}`"])
    if _fl:
        md_lines.extend([
            f"- 問題数: {_fl['n']}（方向別 {_fl.get('n_by_dir')}）",
            '| 方向 | 新モデル | 現行本番 | 差分 |',
            '|---|---:|---:|---:|',
            f"| overall | {_fl['candidate']['overall']:.2f} | {_fl['baseline']['overall']:.2f} | {_fl['delta_overall']:+.2f} |",
        ])
        for d in DIRS:
            _c, _b, _dd = _fl['candidate'].get(d), _fl['baseline'].get(d), _fl['delta_by_dir'].get(d)
            md_lines.append(f"| {d} | {_c if _c is None else f'{_c:.2f}'} | {_b if _b is None else f'{_b:.2f}'} | {_dd if _dd is None else f'{_dd:+.2f}'} |")
        if _fl.get('bootstrap'):
            md_lines.extend(['', '**対応ありブートストラップ検定（参考・判定には使わない）**'] + _bootstrap_md(_fl['bootstrap'], DIRS))
    else:
        md_lines.append('- **未実行**（上の状態を参照。ゲートは Blind のみで判定）')
    if care_ref:
        md_lines.extend(['', f"## 介護分野・正解訳つき chrF++（Blind のうち正解訳がある {care_ref['n']}問、参考・判定には使わない）",
                         f"- 新モデル {care_ref['candidate']:.2f} / 現行本番 {care_ref['baseline']:.2f}（方向別の問題数 {care_ref['n_by_dir']}）"]
                        + _bootstrap_md(care_ref['bootstrap'], DIRS))

    md_out = os.path.join(work_dir, pipe['stat_eval_report_md'])
    with open(md_out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')
    print('\n'.join(md_lines))
    _prof.mark('統計検定・ブラインド昇格ゲート・レポート保存')
    _prof.summary()
    return report_json


def rescore_gate_from_cache(work_dir: str = DEFAULT_WORK_DIR, out_name: str = 'stat_eval_rescore'):
    """[ColabMagi 2026-12-19] 保存済みの訳（gen_cache/*.json）を、いまの rules.json で採点し直す。GPU・推論なし。
    旧ルールで記録された合格率（例: 旧本番 98.53%）を、いまの基準の正しい値に置き換えて見るためのもの。
    本番・ゲートの判定は変えない。結果は {out_name}.json / .md に書く。"""
    import glob, json, os
    cfg = _load_rules_cfg(work_dir)
    pipe, stat_cfg = cfg['pipeline'], cfg['stat_eval']
    with open(os.path.join(work_dir, pipe['stat_eval_benchmark_file']), encoding='utf-8') as f:
        items = json.load(f)['items']
    dev_cats = set(stat_cfg['dev_categories'])
    blind = [i for i, it in enumerate(items) if it['category'] not in dev_cats]
    dirs = ('ja->ne', 'ne->ja', 'ja->vi', 'vi->ja')
    paths = sorted(glob.glob(os.path.join(work_dir, 'gen_cache', '*.json')) +
                   glob.glob(os.path.join(work_dir, 'prod_eval_cache', '*.json')), key=os.path.getmtime)
    res = []
    for pth in paths:
        try:
            with open(pth, encoding='utf-8') as f:
                d = json.load(f)
        except Exception:
            continue
        gens = d.get('gens') or d.get('outputs')
        if not isinstance(gens, list) or len(gens) != len(items):
            continue
        sc = _score_gate_outputs(items, gens, cfg)
        k = sum(1 for i in blind if sc['per_pass'][i])
        by_dir = {}
        for dd in dirs:
            ix = [i for i in blind if f"{items[i]['sl']}->{items[i]['tl']}" == dd]
            by_dir[dd] = round(100.0 * sum(1 for i in ix if sc['per_pass'][i]) / max(1, len(ix)), 2)
        res.append({'file': os.path.relpath(pth, work_dir), 'adapter': d.get('adapter') or (d.get('meta') or {}).get('adapter'),
                    'blind_pass': k, 'blind_n': len(blind), 'blind_rate': round(100.0 * k / len(blind), 2),
                    'critical': sum(1 for i in blind if sc['per_crit'][i]), 'by_direction': by_dir,
                    'error_counts': sc['error_counts'], 'semantic_domains': sc['semantic_domain_counts'],
                    '_pass': sc['per_pass']})
    pairs = []
    for a in range(len(res)):
        for b in range(a + 1, len(res)):
            pa, pb = res[a]['_pass'], res[b]['_pass']
            imp = sum(1 for i in blind if pb[i] and not pa[i])
            reg = sum(1 for i in blind if pa[i] and not pb[i])
            pairs.append({'a': res[a]['file'], 'b': res[b]['file'], 'b_better': imp, 'b_worse': reg,
                          'mcnemar': _mcnemar_exact_test(reg, imp)})
    for r in res:
        r.pop('_pass')
    rep = {'rules_version': cfg.get('version'), 'semantic_rules': len(cfg.get('semantic_weakness_rules', [])),
           'results': res, 'pairs': pairs,
           'note': '保存済みの訳をいまのルールで採点し直した値。推論はしていない。判定・本番は変えない'}
    with open(os.path.join(work_dir, out_name + '.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    lines = [f"# 保存済みの訳をいまのルールで採点し直した結果（ルール {rep['semantic_rules']} 件, {rep['rules_version']}）", '',
             '| 訳のファイル | アダプター | Blind 合格率 | 致命 | ' + ' | '.join(dirs) + ' | 数字(t1) |',
             '|---|---|---:|---:|' + '---:|' * len(dirs) + '---:|']
    for r in res:
        lines.append(f"| {r['file']} | {r['adapter']} | {r['blind_rate']}% ({r['blind_pass']}/{r['blind_n']}) | {r['critical']} | "
                     + ' | '.join(f"{r['by_direction'][dd]}%" for dd in dirs) + f" | {r['semantic_domains'].get('t1_numbers', 0)} |")
    if pairs:
        lines += ['', '| A | B | B が良い | B が悪い | p |', '|---|---|---:|---:|---:|']
        lines += [f"| {x['a']} | {x['b']} | {x['b_better']} | {x['b_worse']} | {x['mcnemar']['p_exact']} |" for x in pairs]
    with open(os.path.join(work_dir, out_name + '.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return rep


# ===========================================================================
# [ColabMagi 2026-12-19] アクティブ蒸留（自己蒸留のみ・外部 API は使わない）
#   mine_distill_requests : 学習用の原文（Dev/Blind/外部ベンチ/CareRef と重複しないもの）をいまのモデルで訳し、
#                           ゲートと同じ基準で誤った文を集める。自信のない文（現行本番と訳が割れる・サンプルがばらつく）を優先し、
#                           モデル自身に k 通り訳させて 89 ルール・数字・逆翻訳で正しい訳を選べたら CPO ペア（distill_cpo.jsonl）に追記。
#                           直せなかった文は distill_requests.jsonl に残す（記録のみ）。
#   強化ラウンド（cpo ステージ）: いまの候補アダプターから Phase 3 CPO だけをやり直し（自己蒸留ペア＋オンポリシー誤訳）、
#                           Smart Loop → ゲート → 採取 を繰り返す。CPO の採否チェックに落ちたら止まる。本番昇格は承認制のまま。
# Dev159・Blind・CareRef の問題は採取に一切使わない（物差しを汚さないため）。判定ルールは増やさない。
# ===========================================================================
DISTILL_SFT_FILE = 'distill_sft.jsonl'  # 今は作る処理なし（あれば学習に合流）
DISTILL_CPO_FILE = 'distill_cpo.jsonl'
CLAUDE_CPO_FILE = 'distill_cpo_claude.jsonl'  # ログの誤訳から Claude が作った選好ペア（2026-12-21 ユーザー指示。保管場所だけに置く）
DISTILL_REQ_FILE = 'distill_requests.jsonl'
_DIRS4 = (('ja', 'ne'), ('ne', 'ja'), ('ja', 'vi'), ('vi', 'ja'))


def _distill_norm(txt: str) -> str:
    import re, unicodedata
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', txt or '')).strip()


def _distill_bench_index(work_dir: str, pipe: dict):
    """ベンチ（2000問・Dev159・外部ベンチ・正解訳つきの追加ベンチ）の文を方向別に集める。完全一致と類似の両方の判定に使う。"""
    import collections, glob, gzip, json, os
    texts = collections.defaultdict(set)   # (lang) -> 正規化文の集合（原文・訳文の両方。どちら向きでも同じ文は使わない）

    def _add(lang, t):
        if lang and t:
            texts[lang].add(_distill_norm(t))
    b2 = os.path.join(work_dir, pipe.get('stat_eval_benchmark_file', 'eval_benchmark_2000.json'))
    if os.path.isfile(b2):
        with open(b2, encoding='utf-8') as f:
            for it in json.load(f)['items']:
                _add(it['sl'], it['src'])
                _add(it['tl'], it.get('ref'))
    b1 = os.path.join(work_dir, pipe.get('eval_benchmark_file', 'eval_benchmark_159.json'))
    if os.path.isfile(b1):
        with open(b1, encoding='utf-8') as f:
            d = json.load(f)
        for sl, tl, s in d.get('std_tests', []) + d.get('unseen_tests', []):
            _add(sl, s)
    for p in sorted(glob.glob(os.path.join(work_dir, 'external_bench_*.jsonl.gz'))):
        try:
            with gzip.open(p, 'rt', encoding='utf-8') as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    dd = _ext_bench_direction(r)
                    if '->' in dd:
                        sl, tl = dd.split('->', 1)
                        s, t = _ext_bench_texts(r)
                        _add(sl, s)
                        _add(tl, t)
        except Exception as e:
            print(f'⚠️ [蒸留] 外部ベンチを読めません {os.path.basename(p)}: {e}')
    for p in sorted(glob.glob(os.path.join(work_dir, '*careref*.json')) + glob.glob(os.path.join(work_dir, '*CareRef*.json'))):
        try:
            with open(p, encoding='utf-8') as f:
                d = json.load(f)
            for it in (d.get('items') if isinstance(d, dict) else d) or []:
                _add(it.get('sl') or it.get('src_lang'), it.get('src') or it.get('source'))
                _add(it.get('tl') or it.get('tgt_lang'), it.get('ref') or it.get('reference') or it.get('target'))
        except Exception as e:
            print(f'⚠️ [蒸留] 追加ベンチを読めません {os.path.basename(p)}: {e}')
    for it in (_care_ref_rows(work_dir) + _glossary50_rows(work_dir, pipe) + _field_reg_rows(work_dir, pipe) + _weak_area_rows(work_dir, pipe)
               + _fresh_judge_rows(work_dir) + _new_main_rows(work_dir)):  # CareRef-200・Glossary-50・FieldReg-48・まっさらな問題と似た文は採取・自己蒸留に使わない
        _add(it.get('sl'), it.get('src'))
        _add(it.get('tl'), it.get('ref'))
    return {k: sorted(v) for k, v in texts.items()}


def _distill_too_similar(lang: str, text: str, bench: dict, thr: float = 0.7):
    """ベンチの文と完全一致、または文字の類似度が thr 以上なら、その文を返す。"""
    import difflib
    t = _distill_norm(text)
    for b in bench.get(lang, ()):
        if b == t:
            return b
        if abs(len(b) - len(t)) > max(len(b), len(t)) * (1 - thr):
            continue
        sm = difflib.SequenceMatcher(None, t, b, autojunk=False)
        if sm.real_quick_ratio() >= thr and sm.quick_ratio() >= thr and sm.ratio() >= thr:
            return b
    return None


def _distill_target_issue(sl: str, tl: str, src: str, tgt: str, cfg: dict):
    """教師の訳そのものの検査。問題が無ければ ''。ゲートと同じ規則＋数字の一致＋文字種。"""
    import re
    if not src or not tgt or src.strip() == tgt.strip():
        return 'empty_or_copy'
    if '<|plamo:' in tgt:
        return 'special_tok'
    if tl == 'ne' and (re.search(r'[ぁ-んァ-ヶ一-龥]', tgt) or not re.search(r'[\u0900-\u097F]', tgt)):
        return 'script'
    if tl == 'vi' and (re.search(r'[ぁ-んァ-ヶ一-龥\u0900-\u097F]', tgt) or not re.search(r'[A-Za-zÀ-ỹ]', tgt)):
        return 'script'
    if tl == 'ja' and (re.search(r'[\u0900-\u097F]', tgt) or not re.search(r'[ぁ-んァ-ヶ一-龥]', tgt)):
        return 'script'
    if sl == 'ja' and not re.search(r'[ぁ-んァ-ヶ一-龥]', src):
        return 'src_script'
    if sl == 'ne' and not re.search(r'[\u0900-\u097F]', src):
        return 'src_script'
    if len(tgt) > max(180, len(src) * 6) or len(tgt) < max(2, int(len(src) * 0.15)):
        return 'length'
    ng = tuple(cfg.get('data_prep', {}).get('ng_ne_strict', []))
    if tl == 'ne' and any(n in tgt for n in ng):
        return 'ng_strict'
    why = _faithfulness_issue(sl, tl, src, tgt, cfg.get('audit_inversion_rules', []))
    if why:
        return why
    for sr in cfg.get('semantic_weakness_rules', []):
        if _rule_matches(sr, sl, tl, src, tgt):
            return 'sem:' + str(sr.get('reason') or sr.get('domain'))
    dmap = str.maketrans('०१२३४५६७८९０１２３４５６７８９', '01234567890123456789')
    sn = sorted(re.findall(r'\d+(?:[.,:/]\d+)?', src.translate(dmap)))
    tn = sorted(re.findall(r'\d+(?:[.,:/]\d+)?', tgt.translate(dmap)))
    if sn and sn != tn:
        return 'digits_mismatch'
    if sl == 'ne' and tl == 'ja' and _ne_numword_missing(src, tgt):
        return 'ne_numword_missing'
    return ''


def _distill_relevant(r: dict, sem_rules: list) -> bool:
    """禁止・数字・症状などゲートの規則に関わる原文か（On-Policy 採取と同じ考え方）。"""
    import re
    sl, tl, s = r['src_lang'], r['tgt_lang'], r['source']
    if re.search(r'[0-9]', s) or _is_prohibition_or_number_row({'source': s, 'target': ''}):
        return True
    if sl == 'ja' and tl in ('ne', 'vi') and re.search(_JA_PROHIBIT_RE, s):
        return True
    if sl == 'ne' and tl == 'ja' and _ne_numword_missing(s, ''):
        return True
    for sr in sem_rules:
        if (sr.get('sl') and sr['sl'] != sl) or (sr.get('tl') and sr['tl'] != tl):
            continue
        if sr.get('src_any') and any(_src_word_hit(w, s, sr.get('src_word_boundary', False)) for w in sr['src_any']):
            return True
        if sr.get('src_regex') and re.search(sr['src_regex'], s):
            return True
    return False


def _distill_error_reasons(sl, tl, src, pred, cfg, ref=None) -> list:
    import re
    out = []
    why = _faithfulness_issue(sl, tl, src, pred, cfg.get('audit_inversion_rules', []))
    if why:
        out.append(why)
    for sr in cfg.get('semantic_weakness_rules', []):
        if _rule_matches(sr, sl, tl, src, pred):
            out.append(str(sr.get('reason') or sr.get('domain')))
    if re.search(r'[0-9]', src) and not re.search(r'[0-9०-९]', pred):
        out.append('num_miss')
    if sl == 'ne' and tl == 'ja':
        miss = _ne_numword_missing(src, pred)
        if miss:
            out.append('ne_numword:' + ','.join(map(str, miss)))
    if not out and ref is not None:
        cn, pn = _extract_ascii_nums(ref), _extract_ascii_nums(pred)
        if cn and cn != pn:
            out.append('digits_mismatch')
        elif _PROHIB_PAT_RE.search(ref) and not _PROHIB_PAT_RE.search(pred):
            out.append('prohibition_dropped')
    return out or ['differs_from_reference']


def _distill_source_rows(work_dir: str, cfg: dict):
    """学習に使う原文の候補（care_*.jsonl・reboot_v2_care_core・legacy）。ベンチと重複する行は除く。"""
    import glob, gzip, json, os
    prep, pipe = cfg['data_prep'], cfg['pipeline']
    paths = [os.path.join(work_dir, fn) for fn in prep.get('priority_datasets_ordered', [])]
    paths += sorted(glob.glob(os.path.join(work_dir, 'care_*.jsonl')))
    rows, seen = [], set()
    for p in paths:
        if not os.path.isfile(p) or p in seen:
            continue
        seen.add(p)
        op = gzip.open if p.endswith('.gz') else open
        with op(p, 'rt', encoding='utf-8') as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                sl = (r.get('src_lang') or r.get('sl') or '').strip()
                tl = (r.get('tgt_lang') or r.get('tl') or '').strip()
                s = (r.get('source') or r.get('src') or '').strip()
                t = (r.get('target') or r.get('tgt') or '').strip()
                if (sl, tl) in _DIRS4 and s and t:
                    rows.append({'src_lang': sl, 'tgt_lang': tl, 'source': s, 'target': t})
    return rows


def _distill_pick_sources(work_dir: str, cfg: dict, max_sources: int, seed: int):
    """誤訳採取に使う学習用の原文を選ぶ（規則に関わる原文・正解訳が規則を満たす・ベンチと重複しない・方向を均等に）。"""
    import collections, random
    pipe = cfg['pipeline']
    bench = _distill_bench_index(work_dir, pipe)
    bench_sets = {k: set(v) for k, v in bench.items()}
    sem_rules = cfg.get('semantic_weakness_rules', [])
    pool, skipped_bench = [], 0
    for r in _distill_source_rows(work_dir, cfg):
        if not _distill_relevant(r, sem_rules) or _distill_target_issue(r['src_lang'], r['tgt_lang'], r['source'], r['target'], cfg):
            continue
        if _distill_norm(r['source']) in bench_sets.get(r['src_lang'], ()):
            skipped_bench += 1
            continue
        pool.append(r)
    uniq = {(r['src_lang'], r['tgt_lang'], r['source']): r for r in pool}
    pool = list(uniq.values())
    random.Random(seed).shuffle(pool)
    # 方向がかたよらないよう、方向ごとに均等に取る
    by_dir = collections.defaultdict(list)
    for r in pool:
        by_dir[(r['src_lang'], r['tgt_lang'])].append(r)
    picked = []
    while len(picked) < max_sources and any(by_dir.values()):
        for k in list(by_dir):
            if by_dir[k] and len(picked) < max_sources:
                picked.append(by_dir[k].pop())
    return picked, len(pool), skipped_bench


def _distill_select_requests(picked, preds, cfg, max_requests: int, adapter_name: str = ''):
    """誤った訳だけを依頼にする。種類ごとに順番に取り、同じ種類ばかりにしない。"""
    import collections
    reqs, kinds = [], collections.Counter()
    for r, p in zip(picked, preds):
        p = (p or '').strip()
        if not _is_model_output_erroneous(r['src_lang'], r['tgt_lang'], r['source'], r['target'], p, cfg):
            continue
        rs = _distill_error_reasons(r['src_lang'], r['tgt_lang'], r['source'], p, cfg, ref=r['target'])
        kinds[rs[0].split(':')[0]] += 1
        reqs.append({'sl': r['src_lang'], 'tl': r['tgt_lang'], 'src': r['source'], 'ref': r['target'],
                     'model_out': p, 'reasons': rs, 'adapter': adapter_name})
    # 同じ種類ばかりにならないよう、種類ごとに順番に取る
    by_kind = collections.defaultdict(list)
    for q in reqs:
        by_kind[q['reasons'][0].split(':')[0]].append(q)
    out = []
    while len(out) < max_requests and any(by_kind.values()):
        for k in list(by_kind):
            if by_kind[k] and len(out) < max_requests:
                out.append(by_kind[k].pop(0))
    return out, reqs, kinds


def _sample_translations(model, tokenizer, prompts, stop_ids, k: int = 8, temperature: float = 0.8,
                         max_new_toks: int = 192, top_p: float = 0.95):
    """1 つの原文につき k 通りの訳をサンプリングする（自己蒸留用）。パディングの影響を避けるため 1 文ずつ。"""
    import re, torch
    outs = []
    model.eval()
    with torch.inference_mode():
        for pr in prompts:
            inp = tokenizer(pr, return_tensors='pt').to(model.device)
            o = model.generate(**inp, max_new_tokens=max_new_toks, do_sample=True, temperature=temperature, top_p=top_p,
                               num_return_sequences=k, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                               use_cache=bool(getattr(model.config, 'use_cache', False)))
            p_len = inp['input_ids'].shape[1]
            outs.append([re.split(r'<\|plamo:|\n', tokenizer.decode(x[p_len:], skip_special_tokens=True).strip())[0].strip()
                         for x in o])
    return outs


def _self_distill_candidates(sl, tl, src, ref, greedy, samples, cfg) -> list:
    """サンプルのうち、規則・数字の検査を通り、正解訳と比べて誤りの無いもの（重複・貪欲訳と同じものは除く）。"""
    seen, out = set(), []
    for s in samples:
        s = (s or '').strip()
        if not s or s == (greedy or '').strip() or s in seen:
            continue
        seen.add(s)
        if _distill_target_issue(sl, tl, src, s, cfg):
            continue
        if _is_model_output_erroneous(sl, tl, src, ref, s, cfg):
            continue
        out.append(s)
    return out


def _self_distill_pick(src: str, cands: list, back: dict, ref_back: str, chrf_fn, min_chrf: float = 30.0, margin: float = 10.0):
    """逆翻訳が原文にいちばん近い候補を選ぶ。原文の数字が逆翻訳に残らないもの、近さが足りないものは採らない。"""
    import re
    dmap = str.maketrans('०१२३४५६७८९０１２３４５６７８９', '01234567890123456789')
    src_nums = sorted(re.findall(r'\d+', src.translate(dmap)))
    floor = min_chrf
    if ref_back:
        floor = max(min_chrf, chrf_fn(ref_back, src) - margin)
    best, best_sc = None, -1.0
    for c in cands:
        bt = back.get(c, '')
        if src_nums and sorted(re.findall(r'\d+', bt.translate(dmap))) != src_nums:
            continue
        sc = chrf_fn(bt, src)
        if sc >= floor and sc > best_sc:
            best, best_sc = c, sc
    return best, best_sc


def _diversity_stats(samples: list, chrf_fn) -> dict:
    """各原文の k 通りの訳から、異なる訳の割合（distinct）と、訳どうしの chrF++ の平均（self_chrf, 高いほど似通う）。"""
    import itertools
    dist, sims = [], []
    for ss in samples:
        ss = [x.strip() for x in ss if x and x.strip()]
        if len(ss) < 2:
            continue
        dist.append(len(set(ss)) / len(ss))
        pairs = list(itertools.combinations(ss[:6], 2))
        sims.append(sum(chrf_fn(a, b) for a, b in pairs) / len(pairs))
    return {'n': len(dist), 'distinct': round(sum(dist) / max(1, len(dist)), 4),
            'self_chrf': round(sum(sims) / max(1, len(sims)), 2)}


def _probe_candidate_diversity(md, tok, work_dir: str, cfg: dict, stop, scfg: dict) -> dict:
    """毎ラウンド同じ原文（固定の種で選ぶ学習用の文 64 件）で、温度つきサンプリング 8 通りのばらつきを測る。"""
    import torch
    n = int(scfg.get('diversity_probe_n', 64))
    rows, _, _ = _distill_pick_sources(work_dir, cfg, n, 2026122001)
    if not rows:
        return None
    prompts = [_build_pfml3_prefix({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source']}) for r in rows]
    torch.manual_seed(2026122001)
    ss = _sample_translations(md, tok, prompts, stop, k=int(scfg.get('samples', 8)), temperature=float(scfg.get('temperature', 0.8)))
    sb = _import_sacrebleu()
    st = _diversity_stats(ss, lambda a, b: sb.sentence_chrf(a, [b], word_order=2).score)
    print(f"🌈 [蒸留:多様性] 固定 {st['n']} 文 × 8 通り: 異なる訳の割合 {st['distinct']:.3f} / 訳どうしの似通い chrF++ {st['self_chrf']:.1f}")
    return st


def mine_distill_requests(work_dir: str = DEFAULT_WORK_DIR, out_dir: str = DEFAULT_OUT_DIR, adapter_name: str = None,
                          max_sources: int = None, max_requests: int = None, seed: int = 2026121901):
    """[蒸留 1/2] 学習用の原文（Dev/Blind/外部ベンチは使わない）で、いまのモデルの誤訳を集める（GPU 推奨）。
      (3) 自信のない文を優先: 比較用アダプター（現行本番）と訳が割れる文、サンプリングで訳がばらつく文を先に扱う
      (2) 自己蒸留: 誤った文はモデル自身に k 通り訳させ、89 ルール・数字・逆翻訳で正しい訳を選べたら CPO ペアにする
      それでも直せなかった文は distill_requests.jsonl に記録だけする"""
    _install_plamo_kv_fix()
    import gc, json, os, time, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    dcfg = cfg.get('distill') or {}
    scfg = dcfg.get('self_distill') or {}
    max_sources = int(max_sources or dcfg.get('mine_max_sources', 1000))
    max_requests = int(max_requests or dcfg.get('max_requests', 40))
    if adapter_name is None:
        adapter_name = next((a for a in (pipe['output_adapter_name'], 'adapter_production_current')
                             if os.path.isfile(os.path.join(work_dir, a, 'adapter_config.json'))), None)
    assert adapter_name, '❌ 誤訳を集めるアダプターがありません'
    cmp_name = dcfg.get('compare_adapter', 'adapter_production_current')
    if not cmp_name or cmp_name == adapter_name or not os.path.isfile(os.path.join(work_dir, cmp_name, 'adapter_config.json')):
        cmp_name = None
    picked, n_pool, skipped_bench = _distill_pick_sources(work_dir, cfg, max_sources, seed)
    print(f'⛏️ [蒸留:採取] 候補 {n_pool} 行（ベンチ一致で除外 {skipped_bench}）から {len(picked)} 行を {adapter_name} で訳します'
          + (f'（{cmp_name} とも比べて、訳が割れる文を優先）' if cmp_name else ''))
    rt = _configure_runtime_resources(torch)
    has_cuda, use_bf16 = rt['has_cuda'], rt['use_bf16']
    bs = int(rt.get('inf_bs', 24))
    tok = AutoTokenizer.from_pretrained(pipe['model_id'], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tag = tok.convert_tokens_to_ids('<|plamo:tag|>')
    stop = list({t for t in [tok.eos_token_id, tag] if t is not None and t >= 0})
    base = AutoModelForCausalLM.from_pretrained(pipe['model_id'], trust_remote_code=True,
                                                dtype=(torch.bfloat16 if use_bf16 else torch.float32),
                                                device_map=({'': 0} if has_cuda else 'cpu'))
    t0 = time.time()
    prompts = [_build_pfml3_prefix({'src_lang': r['src_lang'], 'tgt_lang': r['tgt_lang'], 'source': r['source']}) for r in picked]
    cmp_preds = None
    if cmp_name:
        mc = PeftModel.from_pretrained(base, _stage_adapter_from_drive(work_dir, out_dir, cmp_name, local_prefix='distill_stage_'))
        mc.eval()
        cmp_preds = _translate_batched_safe(mc, tok, prompts, stop, init_bs=bs, max_new_toks=192,
                                            label=f'蒸留:比較({cmp_name})', log_every=max(1, len(prompts) // 4))
        base = mc.unload()
        if hasattr(base, 'peft_config'):
            try:
                delattr(base, 'peft_config')
            except Exception:
                pass
        del mc
    md = PeftModel.from_pretrained(base, _stage_adapter_from_drive(work_dir, out_dir, adapter_name, local_prefix='distill_stage_'))
    md.eval()
    diversity = None
    try:  # [ColabMagi 2026-12-20] 崩壊の見張り: 毎回同じ 64 文を 8 通り訳させ、訳のばらつきを測る（似通ってきたら自己模倣）
        diversity = _probe_candidate_diversity(md, tok, work_dir, cfg, stop, scfg)
    except Exception as e:
        print(f'⚠️ [蒸留:多様性] 測定を省略: {type(e).__name__}: {str(e)[:160]}')
    preds = _translate_batched_safe(md, tok, prompts, stop, init_bs=bs, max_new_toks=192,
                                    label='蒸留:採取', log_every=max(1, len(prompts) // 4))
    _, errs, kinds = _distill_select_requests(picked, preds, cfg, 10 ** 9, adapter_name)
    src_idx = {(r['src_lang'], r['tgt_lang'], r['source']): i for i, r in enumerate(picked)}
    for q in errs:
        i = src_idx[(q['sl'], q['tl'], q['src'])]
        q['disagree'] = bool(cmp_preds is not None and (cmp_preds[i] or '').strip() != (preds[i] or '').strip())
        q['diversity'] = 0.0
    n_dis = sum(1 for q in errs if q['disagree'])
    # (2) 自己蒸留（訳が割れる文から先に）
    self_pairs, fixed = [], set()
    if scfg.get('enabled', True) and errs:
        k = int(scfg.get('samples', 8))
        todo = sorted(errs, key=lambda q: (not q['disagree']))[:int(scfg.get('max_sources', 200))]
        s_prompts = [_build_pfml3_prefix({'src_lang': q['sl'], 'tgt_lang': q['tl'], 'source': q['src']}) for q in todo]
        try:
            samples = _sample_translations(md, tok, s_prompts, stop, k=k, temperature=float(scfg.get('temperature', 0.8)))
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            print(f'⚠️ [蒸留:自己] サンプリングを省略: {type(e).__name__}: {str(e)[:160]}')
            samples = [[] for _ in todo]
        cand_by_q = []
        bt_jobs = []
        for q, ss in zip(todo, samples):
            q['diversity'] = round(len(set(s.strip() for s in ss if s.strip())) / max(1, k), 3)
            cands = _self_distill_candidates(q['sl'], q['tl'], q['src'], q['ref'], q['model_out'], ss, cfg)
            cand_by_q.append(cands)
            for c in cands + [q['ref']]:
                bt_jobs.append((q['tl'], q['sl'], c))
        bt_jobs = list(dict.fromkeys(bt_jobs))
        back = {}
        if bt_jobs:
            bt_out = _translate_batched_safe(md, tok, [_build_pfml3_prefix({'src_lang': a, 'tgt_lang': b, 'source': c})
                                                       for a, b, c in bt_jobs], stop, init_bs=bs, max_new_toks=192,
                                             label='蒸留:逆翻訳', log_every=max(1, len(bt_jobs) // 4))
            back = {(a, b, c): o for (a, b, c), o in zip(bt_jobs, bt_out)}
        sb = _import_sacrebleu()

        def _chrf(h, r):
            return sb.sentence_chrf(h or '', [r], word_order=2).score
        for q, cands in zip(todo, cand_by_q):
            if not cands:
                continue
            bmap = {c: back.get((q['tl'], q['sl'], c), '') for c in cands}
            best, sc = _self_distill_pick(q['src'], cands, bmap, back.get((q['tl'], q['sl'], q['ref']), ''), _chrf,
                                          min_chrf=float(scfg.get('bt_min_chrf', 30.0)), margin=float(scfg.get('bt_margin', 10.0)))
            if best:
                fixed.add((q['sl'], q['tl'], q['src']))
                dom = 'selfdistill_' + q['reasons'][0].split(':')[0]
                self_pairs.append({'src_lang': q['sl'], 'tgt_lang': q['tl'], 'direction': f"{q['sl']}->{q['tl']}",
                                   'source': q['src'], 'chosen': best, 'rejected': q['model_out'], 'tag': dom,
                                   'origin': 'self_distill', 'bt_chrf': round(sc, 1), 'date': time.strftime('%Y%m%d', time.gmtime())})
    del md, base
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()
    # 自己蒸留の CPO ペアを追記（既存と重複しないもの・ベンチと似ていないもの）
    added_self = 0
    if self_pairs:
        bench = _distill_bench_index(work_dir, pipe)
        have = _distill_existing_cpo_keys(work_dir, cfg)
        with open(os.path.join(work_dir, DISTILL_CPO_FILE), 'a', encoding='utf-8') as f:
            for r in self_pairs[:int(scfg.get('max_new_cpo_per_run', 150))]:
                kk = (r['src_lang'], _distill_norm(r['source']))
                if kk in have or _distill_too_similar(r['src_lang'], r['source'], bench) or _distill_too_similar(r['tgt_lang'], r['chosen'], bench):
                    continue
                have.add(kk)
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
                added_self += 1
    # (3) 直せなかった文を、訳が割れる・ばらつく順に記録（次の判断材料）
    rest = [q for q in errs if (q['sl'], q['tl'], q['src']) not in fixed]
    out = _distill_order_requests(rest, max_requests)
    path = os.path.join(work_dir, DISTILL_REQ_FILE)
    with open(path, 'w', encoding='utf-8') as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    rep = {'sources': len(picked), 'errors': len(errs), 'disagree': n_dis, 'self_fixed': len(fixed),
           'self_cpo_added': added_self, 'requests': len(out), 'kinds': dict(kinds), 'compare_adapter': cmp_name, 'file': path,
           'diversity': diversity}
    with open(os.path.join(work_dir, 'distill_mine_report.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"⛏️ [蒸留:採取] 誤訳 {len(errs)}/{len(picked)} 件（うち現行本番と訳が割れる {n_dis}）| 自己蒸留で直せた {len(fixed)} 件 → CPO +{added_self} | "
          f"直せなかった文 {len(out)} 件: {path}（{time.time() - t0:.0f}s）")
    return rep


def _distill_order_requests(errs: list, max_requests: int) -> list:
    """自信のない順（現行本番と訳が割れる → サンプルがばらつく）に並べ、種類ごとに順番に取る。"""
    import collections
    errs = sorted(errs, key=lambda q: (not q.get('disagree', False), -float(q.get('diversity', 0.0))))
    by_kind = collections.OrderedDict()
    for q in errs:
        by_kind.setdefault(q['reasons'][0].split(':')[0], []).append(q)
    out = []
    while len(out) < max_requests and any(by_kind.values()):
        for kk in list(by_kind):
            if by_kind[kk] and len(out) < max_requests:
                out.append(by_kind[kk].pop(0))
    return out


def _distill_existing_cpo_keys(work_dir: str, cfg: dict) -> set:
    import json, os
    keys = set()
    for fn in (cfg['pipeline'].get('cpo_pairs_file') or '', DISTILL_CPO_FILE, CLAUDE_CPO_FILE):
        p = os.path.join(work_dir, fn) if fn else ''
        if p and os.path.isfile(p):
            with open(p, encoding='utf-8') as f:
                for ln in f:
                    if ln.strip():
                        r = json.loads(ln)
                        keys.add((r.get('src_lang'), _distill_norm(r.get('source', ''))))
    return keys


def run_flores_only(
    work_dir: str = DEFAULT_WORK_DIR,
    out_dir: str = DEFAULT_OUT_DIR,
):
    """[ColabMagi] 外部 FLORES-200 devtest（chrF++）だけを、候補(adapter_reboot_v2)と現行本番で評価する。
    Blind 2,000問はやり直さない。本番は一切変えない（レポートを書くだけ）。同じ重みの結果は flores_cache.json から再利用。"""
    _install_plamo_kv_fix()
    import gc, json, os, time, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    cfg = _load_rules_cfg(work_dir)
    pipe = cfg['pipeline']
    stat_cfg = cfg['stat_eval']
    gate = stat_cfg['blind_promotion_gate']
    MODEL_ID = pipe['model_id']
    DIRS = ['ja->ne', 'ne->ja', 'ja->vi', 'vi->ja']
    cand_name = pipe['output_adapter_name']
    base_name = next((b for b in ['adapter_production_current'] + list(pipe['baseline_adapter_candidates'])
                      if os.path.isfile(os.path.join(work_dir, b, 'adapter_config.json'))), None)
    assert os.path.isfile(os.path.join(work_dir, cand_name, 'adapter_config.json')), f'❌ 候補アダプターがありません: {cand_name}'
    assert base_name, '❌ 比較相手のアダプターがありません'

    _f_name = pipe.get('external_flores_gz', 'external_bench_flores200_devtest_4dir.jsonl.gz')
    path, searched = _find_flores_file(work_dir, out_dir, _f_name)
    assert path, f'❌ {_f_name} が見つかりません（探した場所: {searched}）'
    per_dir = int(stat_cfg.get('flores_per_dir', 250))
    f_items, counts, keys = _load_flores_items(path, DIRS, per_dir)
    print(f'🌍 [FLORES-200] {path} | 方向別={counts}')
    assert f_items, f'❌ FLORES-200 の使える行が0件（列名={sorted(keys)}）'
    sacrebleu = _import_sacrebleu()

    rt = _configure_runtime_resources(torch)
    has_cuda, use_bf16 = rt['has_cuda'], rt['use_bf16']
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float32
    init_bs = max(int(stat_cfg['batch_size_bf16'] if use_bf16 else stat_cfg['batch_size_fp32']), rt['inf_bs'])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    TAG_ID = tokenizer.convert_tokens_to_ids('<|plamo:tag|>')
    STOP_IDS = list({tid for tid in [tokenizer.eos_token_id, TAG_ID] if tid is not None and tid >= 0})
    prompts = [_build_pfml3_prefix({'src_lang': x['sl'], 'tgt_lang': x['tl'], 'source': x['src']}) for x in f_items]
    refs = [x['ref'] for x in f_items]
    cache_path = os.path.join(work_dir, 'flores_cache.json')
    cache = _read_json_safe(cache_path)
    sig = _flores_items_sig(f_items)

    def _score(adp_name):
        key = f'{adp_name}|{_adapter_sig(work_dir, adp_name)}|{sig}|{MODEL_ID}'
        if key in cache and cache[key].get('preds'):
            print(f"♻️ [FLORES-200] {adp_name}: 前回の結果を再利用 overall chrF++={cache[key]['overall']:.2f}")
            return cache[key]
        t0 = time.time()
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=eval_dtype,
                                                    device_map=({'': 0} if has_cuda else 'cpu'))
        local = _stage_adapter_from_drive(work_dir, out_dir, adp_name, local_prefix='stat_stage_', force_sync=False)
        md = PeftModel.from_pretrained(base, local)
        md.eval()
        preds = _translate_batched_safe(md, tokenizer, prompts, STOP_IDS, init_bs=init_bs, max_new_toks=256,
                                        label=f'FLORES:{adp_name}', log_every=max(1, len(prompts) // 8))
        sc = {'overall': round(sacrebleu.corpus_chrf(preds, [refs], word_order=2).score, 3), 'preds': list(preds)}
        for d in DIRS:
            dp = [preds[i] for i, x in enumerate(f_items) if f"{x['sl']}->{x['tl']}" == d]
            dr = [refs[i] for i, x in enumerate(f_items) if f"{x['sl']}->{x['tl']}" == d]
            sc[d] = round(sacrebleu.corpus_chrf(dp, [dr], word_order=2).score, 3) if dp else None
        del md, base
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()
        print(f"🌍 [FLORES-200] {adp_name}: overall chrF++={sc['overall']:.2f} ({time.time() - t0:.0f}s)", flush=True)
        cache[key] = sc
        _write_json_safe(cache_path, cache)
        return sc

    fc = _score(cand_name)
    fb = _score(base_name)
    delta = round(fc['overall'] - fb['overall'], 3)
    boot = _bootstrap_by_dir(sacrebleu, [f"{x['sl']}->{x['tl']}" for x in f_items], fc['preds'], fb['preds'], refs, DIRS,
                             n_boot=int(stat_cfg.get('bootstrap_samples', 1000)))
    fc = {k: v for k, v in fc.items() if k != 'preds'}
    fb = {k: v for k, v in fb.items() if k != 'preds'}
    rep = {
        'candidate_name': cand_name, 'baseline_name': base_name, 'n': len(f_items), 'n_by_dir': counts,
        'file': os.path.basename(path), 'candidate': fc, 'baseline': fb, 'delta_overall': delta,
        'delta_by_dir': {d: (round(fc[d] - fb[d], 3) if fc.get(d) is not None and fb.get(d) is not None else None) for d in DIRS},
        'guard_ok': delta >= float(gate.get('flores_min_delta_guard', -0.10)),
        'promote_delta_reached': delta >= float(gate.get('flores_promote_delta_ge', 0.30)),
        'bootstrap': boot,
        'note': 'FLORES のみの評価。昇格判定はしない（Blind ゲートは別）',
    }
    tag = cand_name.replace('adapter_', '')
    with open(os.path.join(work_dir, f'flores_eval_{tag}.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    lines = [f'# FLORES-200 devtest chrF++（{cand_name} 対 {base_name}, {len(f_items)}問）', '',
             '| 方向 | 新モデル | 比較相手 | 差分 |', '|---|---:|---:|---:|',
             f"| overall | {fc['overall']:.2f} | {fb['overall']:.2f} | {delta:+.2f} |"]
    for d in DIRS:
        dd = rep['delta_by_dir'][d]
        lines.append(f"| {d} | {fc[d] if fc[d] is None else f'{fc[d]:.2f}'} | {fb[d] if fb[d] is None else f'{fb[d]:.2f}'} | {dd if dd is None else f'{dd:+.2f}'} |")
    lines.append(f"\n- 劣化ガード(≥{gate.get('flores_min_delta_guard', -0.10)}): {'OK' if rep['guard_ok'] else 'NG'} / "
                 f"昇格水準(≥+{gate.get('flores_promote_delta_ge', 0.30)}): {'到達' if rep['promote_delta_reached'] else '未達'}（参考。昇格はしない）")
    lines.extend(['', '対応ありブートストラップ検定（参考）'] + _bootstrap_md(boot, DIRS))
    with open(os.path.join(work_dir, f'flores_eval_{tag}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return rep
