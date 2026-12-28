# magi-phone-job: w-build-1
# magi-phone-unplugged: ok
# x-front-1（前面での速さ）の準備：PR 363 の 8492ef98 を組み立て、中身の無い翻訳モデルと一緒に ~/.magi-phone/cache に残す。測らない。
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
B=$HOME/.magi-phone/cache/bin-8492ef98; mkdir -p "$B"
cp src/rtranslator-native/target/release/examples/{both_bench,parakeet_bench} "$B/"
# 鍵が記録に残らないように、ここだけ set +x
{ set +x; } 2>/dev/null
for i in 1 2 3 4; do
  curl -fsSL -H "Authorization: Bearer $(cat "$HOME/.magi-phone/token")" -H 'Accept: application/vnd.github.raw' -o "$B/plamo.gz" \
    'https://api.github.com/repos/ichirocc/magi-phone-results/contents/plamo-dummy.gz?ref=assets' && break
  sleep $((i*15))
done
set -x
echo "b5963283152a3f69bd358ebc45490ca9e36de81b87eb92625187f53e827e866b  $B/plamo.gz" | sha256sum -c -
ls -l "$B"
