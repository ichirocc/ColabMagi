# magi-phone-job: t-lang-1
# magi-phone-unplugged: only
# ベトナム語（VietASR v3）とネパール語（Parakeet ne v2）の聞き取りの速さとメモリー。形が同じで中身の無いモデル（phone/make_dummy_lang.py）を使う。
# 書き起こしは意味をなさないので見ない。音は作り物の 5 秒と 10 秒。
set -euxo pipefail
for t in git cargo curl gzip tar sha256sum; do command -v $t; done
state() {
  date '+%F %T'
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree|AnonPages|Mapped)' /proc/meminfo || true
  termux-battery-status 2>/dev/null | grep -E 'plugged|percentage|temperature' || true
  grep Cpus_allowed_list /proc/self/status || true
  grep -E 'cpuset|cpu:' /proc/self/cgroup || true
  for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename "$c") max $(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null) cur $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"; done
}
state
for i in 1 2 3; do
  rm -rf src; git init -q src; git -C src remote add origin https://github.com/ichirocc/MagiTranslator
  git -C src sparse-checkout set rtranslator-native magi-text app/src/main/resources/jane \
    && git -C src fetch -q --depth 1 --filter=blob:none origin dab037a9fe28f9e83d7a083cbf669fefc4cf3e0e \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
( cd src/rtranslator-native && cargo build --release --example zipformer_check --example parakeet_bench --example parakeet_memory )
{ set +x; } 2>/dev/null   # 鍵が記録に残らないように
for i in 1 2 3 4; do
  curl -fsSL -H "Authorization: Bearer $(cat "$HOME/.magi-phone/token")" -H 'Accept: application/vnd.github.raw' -o lang.tar.gz \
    'https://api.github.com/repos/ichirocc/magi-phone-results/contents/lang-dummy.tar.gz?ref=assets' && break
  sleep $((i*15))
done
set -x
echo "3a2554269989f37adf5cd877752e9a98323f81a35261f0d54944578a13575a1d  lang.tar.gz" | sha256sum -c -
mkdir d; tar -xzf lang.tar.gz -C d
E=src/rtranslator-native/target/release/examples
for i in 1 2 3 4; do echo d/5s.f32; echo d/10s.f32; done > list.txt
rc=0
for r in 1 2; do
  state
  for th in 1 4; do
    echo "== vi $r th=$th"; RTRANSLATOR_THREADS=$th $E/zipformer_check d/vi list.txt o.tsv VietASR_ 1.5 || rc=1; cut -f1,4 o.tsv; sleep 10
    echo "== ne $r th=$th"; RTRANSLATOR_THREADS=$th ENC_HASH=1 $E/parakeet_bench d/ne 10 10 10 || rc=1; sleep 10
  done
done
echo "== memory ne"; $E/parakeet_memory d/ne 1 d/10s.f32 || rc=1
state
exit $rc
