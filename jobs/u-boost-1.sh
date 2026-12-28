# magi-phone-job: u-boost-1
# magi-phone-unplugged: only
# クロックを上げる頼み方（BOOST=clamp は uclamp、hint は ADPF）で聞き取りが速くなるか。翻訳を止める時間の上限（合計 0.5 秒）が効くか。
# 正しさのテストやスレッド数の細かい比較は GitHub の ARM 機で済むので、ここではしない。録音は使わない（作った音と決まった 4 文）。
# 版は PR 363 の 8492ef98。聞き取りは保存済みの本物、翻訳は中身の無いモデル（phone/make_dummy.py、
# 訳は意味をなさないので、聞き取りの時間と、方式どうしの 1 文の時間の比だけを見る）。Android が頼みを断っても、結果として残す。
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
    && git -C src fetch -q --depth 1 --filter=blob:none origin 8492ef98aa79ab06ef7d4c11efda8a6ef1d4d4ca \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
( cd src/rtranslator-native && cargo build --release --example both_bench --example parakeet_bench )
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
hear() { ENC_HASH=1 $E/parakeet_bench "$md" 10 10 10 10 | tee hear.txt || rc=1
  [ "$(grep -c 'hash 8dbb0ac349625a95' hear.txt)" = 4 ] || rc=1; sleep 10; }
for n in 1 2; do
  state
  for th in 1 4; do
    export RTRANSLATOR_THREADS=$th
    for b in none clamp hint; do
      echo "== hear $n th=$th boost=$b"
      if [ $b = none ]; then unset BOOST; else export BOOST=$b; fi
      hear
    done
  done
done
unset BOOST RTRANSLATOR_THREADS
state
echo "== both th=4"; $E/both_bench "$md" plamo.gguf 4 6 || rc=1
state
exit $rc
