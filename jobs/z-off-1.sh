# magi-phone-job: z-off-1
# magi-phone-unplugged: only
# 画面が消えている間の動き（PR 366 の 4de3fe7f、both_bench の「screen off」）を、スレッドの上限なし・2・1 で測る。
# 見るのは、聞き取りの時間、1 文の時間（翻訳がたまるか）、電流。前面でなくてよい。w-build-1 が残した中身の無い翻訳モデルを使う。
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
    && git -C src fetch -q --depth 1 --filter=blob:none origin 4de3fe7f5df56f24b3674b39834a9f595cbe47be \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
( cd src/rtranslator-native && cargo build --release --example both_bench )
E=$PWD/src/rtranslator-native/target/release/examples
gzip -dc "$C/bin-8492ef98/plamo.gz" > plamo.gguf
unzip -qo "$Z" -d m; md=$(dirname "$(find m -name encoder.int8.onnx | head -1)")
( set +x; while [ ! -e stop ]; do echo "$(date +%s%3N) $(termux-battery-status | tr -d ' \n')"; sleep 2; done ) > "$OUT/power.txt" 2>&1 &
w=$!
rc=0
# 1 行ごとに時刻(ms)を付ける：どの行の間の電流かを後で分ける
stamp() { set +x; while IFS= read -r l; do echo "$(date +%s%3N) $l"; done; }
for cap in 0 2 1 1 2 0; do
  echo "== cap $cap $(date +%s%3N)"
  SCREEN_OFF_THREADS=$cap "$E/both_bench" "$md" plamo.gguf 4 6 2>&1 | stamp || rc=1
  sleep 15
done
touch stop; wait $w || true
state
exit $rc
