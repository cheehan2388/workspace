#!/bin/bash
# 一直繞：跑 N 圈，每圈結束存一次場景圖並評估，看結果怎麼收斂
#   ./tools/patrol.sh 4            # 4 圈 (需要 mapping.sh sim + graph 已經在跑)
# 每圈結果: data/runs/patrol_<時間>/lap<N>.json + summary.txt
set -e
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"
LAPS="${1:-3}"
OUT="$WS/data/runs/patrol_$(date +%m%d_%H%M)"
mkdir -p "$OUT"
echo "patrol: $LAPS laps -> $OUT"
for lap in $(seq 1 "$LAPS"); do
  # lap 1 = nominal waypoints, later laps shifted randomly (seed = lap) -> new viewpoints
  if [ "$lap" -eq 1 ]; then JIT=""; else JIT="--jitter-all"; fi
  python3 "$WS/tools/home_tour.py" --loops 1 --jitter 0.35 --seed "$lap" $JIT 2>&1 | grep -E "WARN|done" || true
  ros2 topic pub --times 3 /scene_graph/save std_msgs/msg/String "data: save" >/dev/null
  sleep 2
  cp "$WS/data/scene_graph.json" "$OUT/lap$lap.json"
  cp "$WS/data/detections.jsonl" "$OUT/detections_after_lap$lap.jsonl"
  {
    echo "===== after lap $lap ====="
    python3 "$WS/tools/replay_detections.py" "$OUT/detections_after_lap$lap.jsonl" | tail -1
  } | tee -a "$OUT/summary.txt"
done
echo "done -> $OUT/summary.txt"
