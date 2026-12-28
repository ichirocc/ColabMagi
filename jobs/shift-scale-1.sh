# magi-phone-job: shift-scale-1
# magi-phone-unplugged: only
# 勤務表アプリの焼きなまし（C++）を 1/2/4/6/8 本並べたときの手数。作り物の問題だけ。取り込みは C++ のソース数百 KB のみ。
set -eux
state() {
  date '+%F %T'
  termux-battery-status 2>/dev/null | grep -E 'plugged|percentage|temperature' || true
  grep Cpus_allowed_list /proc/self/status || true
  cat /proc/self/cgroup || true
  for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename "$c") max $(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null) cur $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null)"; done
}
for i in 1 2 3; do
  rm -rf src; git init -q src; git -C src remote add origin https://github.com/ichirocc/magi7ichiro-fork
  git -C src sparse-checkout set app/src/main/cpp tools/native \
    && git -C src fetch -q --depth 1 --filter=blob:none origin 187cc24ba2d22b27c0500d8014ee6b7a4e9a0cf9 \
    && git -C src checkout -q FETCH_HEAD && break
  sleep $((i*30))
done
git -C src log -1 --format='%H %ci'
clang++ -O3 -std=c++17 -pthread -I src/app/src/main/cpp src/tools/native/thread_scale_bench.cpp -o scale
sleep 20
for n in 1 2; do
  state; echo "== scale $n"; ./scale 10 1 2 4 6 8 | tee -a "$OUT/scale.txt"
  sleep 20
done
state; echo "== long 8 threads 60 s"; ./scale 60 8 | tee -a "$OUT/scale.txt"
state
