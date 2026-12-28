#!/data/data/com.termux/files/usr/bin/bash
# Google Play 版の Termux だけで回す：Android の予約（Termux 内蔵の termux-job-scheduler）に tick.sh を 15 分ごとに起こさせる。
# 予約の条件は「電池が少なくない」だけ。充電・電池の残り・温度は tick.sh が仕事ごとに見る（充電なしで動くのは「# magi-phone-unplugged: ok」の仕事だけ）。
#   bash ~/.magi-phone/schedule.sh on     予約を入れる（再起動しても残る）
#   bash ~/.magi-phone/schedule.sh off    予約を消し、動いている仕事も止める
#   bash ~/.magi-phone/schedule.sh state  予約と最近の記録を見る
H=$HOME/.magi-phone
ID=4711
case "${1:-}" in
  on)
    command -v termux-job-scheduler >/dev/null || pkg install -y termux-api < /dev/null
    chmod 700 "$H/tick.sh"
    termux-job-scheduler --job-id "$ID" --script "$H/tick.sh" --period-ms 900000 \
      --battery-not-low true --persisted true
    touch "$H/sched.6"; echo "予約しました。15 分ごとに仕事を見に行きます（充電なしで動くのは印のある仕事だけ）。" ;;
  off)
    termux-job-scheduler --cancel --job-id "$ID"
    bash "$H/tick.sh" stop "手で止めた"
    echo "予約を消しました。" ;;
  state)
    termux-job-scheduler --pending
    bash "$H/tick.sh" status 15 ;;
  *) echo "使い方: bash $0 on|off|state"; exit 2 ;;
esac
