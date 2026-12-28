# magi-phone-job: phone-3
# magi-phone-unplugged: only
# スマホでしか分からないことだけの試験：裏の仕事に使えるコアとその速さ、聞き取りの速さ、聞き取りと翻訳を同時に動かしたときの速さ。
# 正しさのテストやスレッド数の細かい比較は GitHub の ARM 機で済むので、ここではしない。録音は使わない（作った音と決まった 4 文）。
# 版は PR 363 の dab037a9（計算の置き場を使い回す）。NO_KEEP=1 で直す前（magi.576 相当）と同じ動きになるので、1 回のビルドで前後を比べる。聞き取りは保存済みの本物、翻訳は PLaMo 0.8B Q4_K_M と同じ大きさで中身の無いモデル（phone/make_dummy.py、
# 取り込み 1.6 MB。訳は意味をなさず文の長さも変わるので、1 語あたりの速さと聞き取りの時間だけを見る）。同時に動かした結果が 1 つずつのときと違えば rc=1。
set -euxo pipefail
for t in git cargo curl unzip gzip tee sha256sum taskset; do command -v $t; done   # 足りない道具は、組み立てる前に分かるように
state() {
  date '+%F %T'
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo || true
  termux-battery-status 2>/dev/null | grep -E 'plugged|percentage|temperature' || true
  grep Cpus_allowed_list /proc/self/status || true
  grep -E 'cpuset|cpu:' /proc/self/cgroup || true
  for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename "$c") max $(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null) cur $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"; done
}
state
C=$HOME/.magi-phone/cache; mkdir -p "$C" m
# 大きな取り込みはしない：聞き取りのモデルは rust-bench-u1 が残したものだけを使う
Z=$C/Parakeet_ja_v5.zip
echo "f3c6bfba176a0f7332cc6aded34311de2366be210a350c316b539e9ea283f434  $Z" | sha256sum -c -
# 要るフォルダだけを取る
for i in 1 2 3; do
  rm -rf src; git init -q src; git -C src remote add origin https://github.com/ichirocc/MagiTranslator
  git -C src sparse-checkout set rtranslator-native magi-text app/src/main/resources/jane \
    && git -C src fetch -q --depth 1 --filter=blob:none origin dab037a9fe28f9e83d7a083cbf669fefc4cf3e0e \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
( cd src/rtranslator-native && cargo build --release --example both_bench --example parakeet_bench --example plamo_speed --example scale_bench )
# 鍵が記録に残らないように、ここだけ set +x
{ set +x; } 2>/dev/null
for i in 1 2 3 4; do
  curl -fsSL -H "Authorization: Bearer $(cat "$HOME/.magi-phone/token")" -H 'Accept: application/vnd.github.raw' -o plamo.gz \
    'https://api.github.com/repos/ichirocc/magi-phone-results/contents/plamo-dummy.gz?ref=assets' && break
  sleep $((i*15))
done
set -x
echo "b5963283152a3f69bd358ebc45490ca9e36de81b87eb92625187f53e827e866b  plamo.gz" | sha256sum -c -
gzip -dc plamo.gz > plamo.gguf
unzip -qo "$Z" -d m
md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
E=src/rtranslator-native/target/release/examples
rc=0
cat /proc/self/cgroup || true
# 使えるコアを 1 つずつ指定して同じ計算をする（1 番小さい番号と大きい番号。大小のコアの差と、指定が効くかを見る）
ok=$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status)
for c in $(echo "$ok" | grep -oE '[0-9]+' | sort -n | sed -n '1p;$p' | uniq); do
  echo "== core $c"; RTRANSLATOR_THREADS=1 ENC_HASH=1 taskset -c "$c" $E/parakeet_bench "$md" 10 || true; sleep 10
done
hear() { RTRANSLATOR_THREADS=$1 ENC_HASH=1 $E/parakeet_bench "$md" 10 10 10 | tee hear.txt || rc=1
  [ "$(grep -c 'hash 8dbb0ac349625a95' hear.txt)" = 3 ] || rc=1; sleep 10; }
for n in 1 2; do
  state
  for th in 4 6; do
    echo "== hear $n th=$th before"; export NO_KEEP=1; hear $th
    echo "== hear $n th=$th after"; unset NO_KEEP; hear $th
  done
done
state
echo "== scale after"; $E/scale_bench || rc=1; state; sleep 15
echo "== plamo th=4 before"; NO_KEEP=1 $E/plamo_speed plamo.gguf 4 6 || rc=1; sleep 10
echo "== plamo th=4 after"; $E/plamo_speed plamo.gguf 4 6 || rc=1; state; sleep 15
echo "== both th=4 before"; NO_KEEP=1 $E/both_bench "$md" plamo.gguf 4 6 || rc=1; state; sleep 15
echo "== both th=4 after"; $E/both_bench "$md" plamo.gguf 4 6 || rc=1
state
exit $rc
