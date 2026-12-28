#!/data/data/com.termux/files/usr/bin/bash
# Google Play 版の Termux だけで回す：Android の予約（Termux 内蔵の termux-job-scheduler）に tick.sh を 15 分ごとに起こさせる。
# 予約の条件は「充電中」「電池が少なくない」。電池 50% 未満・温度は tick.sh 自身が見て、始めない・止める。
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
      --charging true --battery-not-low true --persisted true
    echo "予約しました。充電中に 15 分ごとに仕事を見に行きます。" ;;
  off)
    termux-job-scheduler --cancel --job-id "$ID"
    bash "$H/tick.sh" stop "手で止めた"
    echo "予約を消しました。" ;;
  state)
    termux-job-scheduler --pending
    bash "$H/tick.sh" status 15 ;;
  *) echo "使い方: bash $0 on|off|state"; exit 2 ;;
esac
