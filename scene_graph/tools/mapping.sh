#!/bin/bash
# 掃圖 + Scene Graph 一鍵腳本 (Gazebo 家庭場景)
#
#   ./tools/mapping.sh sim [gui]   # Gazebo 家庭場景 + 橋 + slam_toolbox   (gui=false 無頭)
#   ./tools/mapping.sh graph       # YOLO object_mapper + scene_graph_node
#   ./tools/mapping.sh demo        # 掃好圖之後用: 一次全部開好 (場景+RViz+地圖+場景圖+導航+對話視窗)
#   ./tools/mapping.sh nav         # 導航節點 (收到目標就開過去)
#   ./tools/mapping.sh find 帮我找到床旁边的花瓶      # 一句指令
#   ./tools/mapping.sh chat [-v]   # 一直跟車子對話 (不清楚時它會回來問)；-v 顯示它怎麼決定的
#   ./tools/mapping.sh ask         # 一次問很多奇怪的句子，檢查答案 (不用開模擬器；會問 Claude)
#   ./tools/mapping.sh teleop      # 鍵盤遙控 (i 前進, j/l 轉, k 停, , 後退)
#   ./tools/mapping.sh rviz        # RViz (地圖 + 光達 + 場景圖 markers)
#   ./tools/mapping.sh save [name] # 存地圖 maps/<name>.yaml/.pgm + 場景圖 data/scene_graph.json
#   ./tools/mapping.sh eval        # 場景圖 vs 場景真實家具位置
#   ./tools/mapping.sh stop        # 關掉所有相關程式
set -e
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"
MAP_NAME="${2:-home_map}"
SHARE="$WS/install/scene_graph_pkg/share/scene_graph_pkg"
# ANTHROPIC_API_KEY for scene_graph_node (asks Claude when the rules find nothing). Without .env it uses the rules only.
load_key() { if [ -f "$WS/.env" ]; then set -a; source "$WS/.env"; set +a; fi; }

case "$1" in
  sim)
    exec ros2 launch scene_graph_pkg sim_home.launch.py gui:="${2:-true}" ;;
  graph)
    source "$WS/../scene_graph_env/bin/activate"
    python -m scene_graph_pkg.object_mapper --ros-args -p use_sim_time:=true &
    OM=$!
    trap 'kill -INT $OM 2>/dev/null' EXIT
    load_key
    python -m scene_graph_pkg.scene_graph_node --ros-args -p use_sim_time:=true \
      -p map_yaml:="$WS/maps/$MAP_NAME.yaml" ;;
  demo)
    # two demos on the same ROS domain disturb each other (time jumps back and forth)
    for p in $(pgrep -f "[g]z sim|[s]cene_graph_pkg.navigator|[s]cene_graph_pkg.scene_graph_node"); do
      d=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | sed -n 's/^ROS_DOMAIN_ID=//p')
      if [ "${d:-0}" = "${ROS_DOMAIN_ID:-0}" ]; then
        echo "上一次的 demo 還沒關乾淨。先執行 ./tools/mapping.sh stop"; exit 1
      fi
    done
    exec ros2 launch scene_graph_pkg demo.launch.py map:="$WS/maps/$MAP_NAME.yaml" gui:="${3:-true}" rviz:="${3:-true}" chat:="${3:-true}" ;;
  nav)
    exec python3 -m scene_graph_pkg.navigator --ros-args -p use_sim_time:=true ;;
  find|chat)
    shift; exec python3 "$WS/tools/find.py" "$@" ;;
  ask)
    shift; source "$WS/../scene_graph_env/bin/activate"; load_key
    exec python "$WS/tools/test_queries.py" "$@" ;;
  teleop)
    exec ros2 run teleop_twist_keyboard teleop_twist_keyboard ;;
  rviz)
    exec rviz2 -d "$SHARE/config/mapping.rviz" --ros-args -p use_sim_time:=true ;;
  save)
    mkdir -p "$WS/maps"
    ros2 run nav2_map_server map_saver_cli -f "$WS/maps/$MAP_NAME" --ros-args -p save_map_timeout:=10.0
    ros2 topic pub --times 3 /scene_graph/save std_msgs/msg/String "data: save" >/dev/null
    echo "地圖: $WS/maps/$MAP_NAME.yaml  場景圖: $WS/data/scene_graph.json" ;;
  eval)
    exec python3 "$WS/tools/eval_scene_graph.py" "$WS/data/scene_graph.json" "$SHARE/sim/worlds/home_objects.json" ;;
  stop)
    # [x]yz: the regex can't match its own text in a parent shell's command line
    pkill -INT -f "[d]emo.launch|[s]im_home.launch|[o]bject_mapper|[s]cene_graph_node|[n]avigator|[t]eleop_twist" || true
    sleep 2
    pkill -f "[g]z sim|[p]arameter_bridge|[s]lam_toolbox|[a]mcl|[m]ap_server|[l]ifecycle_manager|[s]tatic_transform_publisher|[o]bject_mapper|[s]cene_graph_node|[t]ools/find.py" || true
    echo stopped ;;
  *)
    sed -n 2,15p "$0"; exit 1 ;;
esac
