# magi-phone-job: rust-both-1
# magi-phone-unplugged: ok
# 聞き取り（Parakeet）と翻訳（公開版の PLaMo 0.8B Q4_K_M）を同時に動かしたときの速さ。録音は使わない（作った音 6 秒と決まった 4 文）。
# 3 つの分け方（等分・聞き取り優先・聞き取り中は翻訳を止める）を比べる。結果が 1 つずつのときと違えば rc=1 になる。
set -eux
state() {
  date '+%F %T'
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo || true
  termux-battery-status 2>/dev/null | grep -E 'plugged|percentage|temperature' || true
  grep Cpus_allowed_list /proc/self/status || true
  for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename "$c") max $(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null) cur $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"; done
}
state
C=$HOME/.magi-phone/cache; mkdir -p "$C" m
# get URL 名前 SHA256：大きなモデルはスマホに残して使い回す。途中で切れたら続きから取る
get() {
  [ -s "$C/$2" ] && return 0
  local i
  for i in 1 2 3 4 5; do curl -fsSL -C - -o "$C/$2.part" "$1" && break; sleep $((i*15)); done
  echo "$3  $C/$2.part" | sha256sum -c - || { rm -f "$C/$2.part"; return 1; }
  mv "$C/$2.part" "$C/$2"
}
# magi.576 に入る版（PR 359）。要るフォルダだけを取る
for i in 1 2 3; do
  rm -rf src; git init -q src; git -C src remote add origin https://github.com/ichirocc/MagiTranslator
  git -C src sparse-checkout set rtranslator-native magi-text app/src/main/resources/jane \
    && git -C src fetch -q --depth 1 --filter=blob:none origin f296e91b6822a5cc792fdbddbe97ee7d3419b591 \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
( cd src/rtranslator-native && cargo build --release --example both_bench )
get https://github.com/ichirocc/ColabMagi/releases/download/parakeet-ja-v5/Parakeet_ja_v5.zip Parakeet_ja_v5.zip f3c6bfba176a0f7332cc6aded34311de2366be210a350c316b539e9ea283f434
get https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/resolve/main/plamo-3-translate-0.8b-Q4_K_M.gguf plamo-3-translate-0.8b-Q4_K_M.gguf 70891ec70dc7ab4205745a38307867c2881b99239f20327927633abfe4bc9ec6
unzip -qo "$C/Parakeet_ja_v5.zip" -d m
md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
rc=0
for th in 4 6; do
  echo "== both th=$th"; date '+%T'
  src/rtranslator-native/target/release/examples/both_bench "$md" "$C/plamo-3-translate-0.8b-Q4_K_M.gguf" $th 8 || rc=1
  sleep 30
done
state
exit $rc
