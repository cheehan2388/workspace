# Scene Graph：掃圖 + 建立場景圖（Gazebo 家庭場景）

讓車子在家裡繞一圈，產出兩樣東西：

1. **SLAM 地圖**：`maps/home_map.yaml` / `.pgm`（牆、家具腳的佔據格地圖）
2. **場景圖**：`data/scene_graph.json`（每個家具是什麼、在地圖上哪裡、彼此的空間關係）

之後語義導航（例如「去電視右邊的花瓶」）會查場景圖拿到座標，再交給導航層去開。

> **互動教學（用瀏覽器開）：`docs/tf_lesson.html`（車子在哪）→ `docs/scene_graph_lesson.html`（怎麼記住物體、找到花瓶）**

> **場景圖怎麼建立、每個參數做什麼、怎麼調 → [docs/SCENE_GRAPH_PIPELINE.md](docs/SCENE_GRAPH_PIPELINE.md)**

---

## 安裝（第一次）

需要 ROS 2 Jazzy、Gazebo Harmonic、slam_toolbox、nav2（map_server、amcl）。YOLO 和 Claude 用的 Python 環境放在專案資料夾**旁邊**：

```bash
python3 -m venv --system-site-packages ../scene_graph_env
../scene_graph_env/bin/pip install ultralytics anthropic brotli
colcon build --symlink-install --packages-select scene_graph_pkg
```

---

## 叫車子去找東西（地圖和場景圖已經掃好）

```bash
./tools/mapping.sh stop      # 先關掉上一次沒關乾淨的
./tools/mapping.sh demo      # 一次全部開好：Gazebo + RViz + 定位 + 場景圖 + 導航 + 對話視窗
```

`demo` 執行的是 `ros2 launch scene_graph_pkg demo.launch.py`。在 chat 視窗打字，例如「去花瓶」；「停下來」會馬上停車。
對話視窗用 Windows Terminal 開。沒有的話另外開一個終端機：

```bash
./tools/mapping.sh chat                          # 一直對話；加 -v 顯示它怎麼決定的
./tools/mapping.sh find 帮我找到床旁边的花瓶      # 只下一個指令，到了就結束
```

句子怎麼拆成「參考物 + 關係 + 目標」在 `query.py`（關鍵字表，不是語言模型）；
規則找不到物體、或句子裡有聽不懂的字（「靠近」、「臥室」、「我想睡覺」），才問 Claude（`ask_claude.py`，說明寫在 `robot_rules.md`）。
不管答案是誰給的，開車前都要通過 `check.py`：用場景圖的座標重算一次。有錯就退回給 Claude；好幾個都符合（家裡有 4 個花瓶）就問使用者；
算不出來的（「比較高的」）先確認。迴圈在 `harness.py`：最多退回 3 次、問 2 次，30 秒沒有回答就不去。
Claude 只能從場景圖裡選一個物體的編號，位置永遠來自場景圖；沒有適合的就回答沒有，車子不動。
怎麼規劃路線、停在哪裡在 `navigator.py`。支援的關係：
「旁邊 / 附近」、「上面」（桌子上面的花瓶）、「左邊 / 右邊 / 前面 / 後面」（電視機右邊的花瓶）。
左右是以**人站在物體正面、看著它**來算；擺在房間中間、四面都看得到的物體（例如餐桌）沒有正面，車子會直接說分不出左右。

```bash
./tools/mapping.sh ask                    # 一次問 57 句，對答案（不用開模擬器，約 0.7 美元）
./tools/mapping.sh ask 我想睡覺 去桌子      # 試自己的句子
```

### Claude 的設定

```bash
../scene_graph_env/bin/pip install -U anthropic brotli
echo 'ANTHROPIC_API_KEY=你的key' > .env && chmod 600 .env    # .env 已經在 .gitignore，不要 commit
```

`mapping.sh demo` 和 `graph` 會讀 `.env`。沒有 key 或沒有網路時只用規則；規則不確定就問使用者，不會自己猜。
不想用就不要放 `.env`（自己啟動 `scene_graph_node` 時也可以加 `-p llm_model:="''"`）。問的時候，句子和場景圖（物體名稱、座標、距離）會送到 Anthropic。

## 重新掃圖

每個指令開一個終端機（都在專案資料夾下）：

```bash
./tools/mapping.sh sim          # 1. Gazebo 家庭場景 + 橋 + SLAM (加 false = 無頭)
./tools/mapping.sh graph        # 2. YOLO 物體定位 + 場景圖
./tools/mapping.sh rviz         # 3. (選用) 看地圖、光達、場景圖、YOLO 畫面
./tools/mapping.sh teleop       # 4. 鍵盤開車：i 前進 , 後退 j/l 轉 k 停
#    或自動繞場：python3 tools/home_tour.py        (一圈)
#    或一直繞：  ./tools/patrol.sh 4                (4 圈，每圈存檔 + 評估)
./tools/mapping.sh save         # 5. 存地圖 + 場景圖
./tools/mapping.sh eval         # 6. 場景圖 vs 場景裡真實的家具位置
./tools/mapping.sh stop         #    全部關掉
```

開車小技巧：開慢一點，在每個房間原地轉一圈，並從**不同方向**經過家具。
一個物體要從 **≥3 個不同方向（彼此相差 ≥30°）** 被看到、而且 **≥30 次**，才會進入場景圖。

> 重新掃圖前先把舊的 `data/detections.jsonl` 移走，否則新舊紀錄會接在一起。

調參不用重開車：每筆偵測都記錄在 `data/detections.jsonl`，可以離線重播：

```bash
python3 tools/replay_detections.py --min-views 4 --min-view-angle 40 --plot /tmp/plot.png
python3 tools/replay_detections.py --sweep
```

查詢場景圖：

```bash
ros2 topic echo /scene_graph/json --once                    # 整張場景圖
ros2 topic pub --once /scene_graph/query std_msgs/msg/String "data: '床旁邊的花瓶'"
ros2 topic echo /scene_graph/query_result                   # 查詢結果 (並發 /goal_pose)
```

---

## 我們自己的 YOLO：`models/home_seg.pt`

類別：bed, couch, dining table（含茶几）, refrigerator, toilet, tv, vase。**沒有椅子**（椅子在照片裡但不標註）。

```bash
source tools/ds_env.sh
./tools/make_dataset.sh                          # 拍照 + 自動標註（80 + 12 個隨機房間 + 真正的家）
python tools/show_labels.py datasets/home_seg train out.jpg --cls vase     # 用眼睛檢查標註
python tools/train_yolo.py train --epochs 30     # CPU 約 1 小時 50 分
cp runs/home_seg/weights/best.pt models/home_seg.pt   # 車子（object_mapper）用的是這一份
python tools/train_yolo.py test --coco           # 在真正的家考試，和 yolo11s-seg 比
```

在真正的家拍的 240 張（沒有參與訓練）：

| | 找到 (recall) | 框出來是對的 (precision) |
|---|---|---|
| home_seg（conf 0.5） | 94% | 98% |
| 原本的 yolo11s-seg（conf 0.4） | 39% | 83% |

家具模型和訓練時是同一批，只是房間、擺法、光線不同；換成別的家具或真實相機要補資料再訓練。
加新家具：`sim/dataset_scenes.py` 的 `KIT`；加新類別：`make_home_world.py` 的 `CLASSES`。

---

## 整體架構

```
┌──────────────────────── Gazebo Harmonic (gz sim) ────────────────────────┐
│  sim/worlds/home.sdf   12 m x 9 m 的家：客廳 / 餐廳 / 書房臥室 / 浴室     │
│                        家具來自 Gazebo Fuel (椅子、沙發、床、電視、馬桶…)  │
│  sim/models/sg_robot   TurtleBot3 Burger 大小的差速車                     │
│     ├─ 2D 光達  (z 0.11 m, 360°, 8 m)      → gz: /scan                    │
│     ├─ RGB-D 相機 (z 0.55 m, 俯 0.15 rad,  → gz: /camera/image            │
│     │   水平視角 68.8°, 640x480, 10 Hz)        /camera/depth_image         │
│     │                                          /camera/camera_info         │
│     └─ DiffDrive 外掛                       ← gz: /cmd_vel  → /odom, /tf   │
└──────────────────────────────┬───────────────────────────────────────────┘
                               │ ros_gz_bridge (parameter_bridge)
                               ▼
┌──────────────────────────── ROS 2 Jazzy ─────────────────────────────────┐
│                                                                          │
│  static_transform_publisher   base_link → lidar_link, camera_link        │
│                                                                          │
│  ┌─────────────────┐ /scan, /tf(odom→base_link)                          │
│  │  slam_toolbox   │──────────────► /map  +  TF map → odom               │
│  └─────────────────┘                    │                                │
│                                         │ TF: map→odom→base_link→camera  │
│  /camera/image ──────┐                  ▼                                │
│  /camera/depth_image ┼──►┌─────────────────────────┐                     │
│  /camera/camera_info ┘   │  object_mapper          │                     │
│                          │  1. home_seg (YOLO11n-seg) 分割     │                     │
│                          │  2. mask 深度 → 3D 點    │                     │
│                          │  3. TF → 地圖座標 (x,y)  │                     │
│                          └───────────┬─────────────┘                     │
│                                      │ /scene_graph/detections (JSON)    │
│                                      ▼                                   │
│                          ┌─────────────────────────┐                     │
│                          │  scene_graph_node       │──► /scene_graph/json│
│                          │  • 同類 + 距離近 → 合併  │──► /scene_graph/markers (RViz)
│                          │  • ≥3 個不同方向才確認   │──► data/scene_graph.json
│                          │  • 算 near / closest_to  │                     │
│  /scene_graph/query ───► │  • 中文語義查詢          │──► /scene_graph/query_result
│                          └─────────────────────────┘──► /goal_pose        │
│                                                                          │
│  teleop_twist_keyboard / tools/home_tour.py ──► /cmd_vel                 │
│  map_saver_cli (mapping.sh save) ◄── /map  ──► maps/home_map.yaml/.pgm   │
└──────────────────────────────────────────────────────────────────────────┘
```

### 一個物體怎麼從「畫面」變成「地圖上的點」

詳細步驟、數學和設計理由見 [docs/SCENE_GRAPH_PIPELINE.md](docs/SCENE_GRAPH_PIPELINE.md)。簡短版：

1. **偵測**：home_seg (YOLO11n-seg) 找出物體和它的 mask。
2. **3D**：mask 內每個像素用深度 + 相機內參反投影成 3D 點，取中位數。
3. **地圖座標**：`map→odom`（最新）× `odom→camera_link`（拍照當下）。
4. **合併**：同類、距離在半徑內的偵測視為同一個物體（`core.py`）。
5. **確認**：從 ≥3 個不同方向看到才算數。

### 座標系

車子出生在世界原點 (0, 0)、朝 +x。SLAM 的 `map` 原點 = 出生點，所以 **地圖座標 = Gazebo 世界座標**，
可以直接跟 `sim/worlds/home_objects.json`（家具真實位置）比對，這就是 `mapping.sh eval` 做的事。

---

## 檔案

| 路徑 | 說明 |
|---|---|
| `tools/mapping.sh` | 一鍵腳本（demo / chat / find / ask / sim / graph / nav / teleop / rviz / save / eval / stop） |
| `tools/home_tour.py` | 自動繞場：照路徑點開，在每個房間原地轉一圈 |
| `tools/patrol.sh` | 一直繞：N 圈，每圈存檔 + 評估 |
| `tools/replay_detections.py` | 用記錄的偵測離線重建場景圖（調參、sweep、畫圖） |
| `tools/record_camera.py` | 錄影：相機畫面 + YOLO 畫面並排 |
| `src/scene_graph_pkg/scene_graph_pkg/core.py` | 合併 / 視點 / 確認 / 關係（純 Python，沒有 ROS） |
| `docs/SCENE_GRAPH_PIPELINE.md` | 技術實現路線 |
| `tools/record_demo.py` | 在開著的 demo 上跑 7 句測試並錄影（英文字幕） |
| `tools/find.py` | 對話視窗（`mapping.sh chat`）和單一指令（`mapping.sh find`） |
| `tools/test_queries.py` | 57 句問答測試（`mapping.sh ask`） |
| `src/scene_graph_pkg/launch/demo.launch.py` | 一次開好整個 demo |
| `tools/make_dataset.sh`, `capture_dataset.py`, `show_labels.py`, `train_yolo.py` | YOLO 資料集、檢查、訓練、考試 |
| `src/scene_graph_pkg/scene_graph_pkg/query.py` | 中文句子 → 目標物體（規則） |
| `src/scene_graph_pkg/scene_graph_pkg/ask_claude.py` | 規則聽不懂時，請 Claude 從場景圖選物體 |
| `src/scene_graph_pkg/scene_graph_pkg/robot_rules.md` | 給 Claude 的說明：什麼時候去、什麼時候問。改了下一句話就生效 |
| `src/scene_graph_pkg/scene_graph_pkg/check.py` | 檢查答案：物體存在、使用者說過、意思一致、位置正確、只有一個 |
| `src/scene_graph_pkg/scene_graph_pkg/harness.py` | 想 → 檢查 → 問使用者的迴圈（沒有 ROS，`test/test_harness.py` 測試） |
| `src/scene_graph_pkg/scene_graph_pkg/navigator.py` | `/goal_pose`（物體位置）→ 規劃路線、開過去、面向物體 |
| `src/scene_graph_pkg/config/localize_home.yaml` | demo 模式的定位（AMCL）參數 |
| `tools/eval_scene_graph.py` | 場景圖 vs 真實家具位置（找到幾個、誤差多少、多出幾個） |
| `src/scene_graph_pkg/launch/sim_home.launch.py` | Gazebo + 橋 + static TF + slam_toolbox (+ RViz) |
| `src/scene_graph_pkg/scene_graph_pkg/object_mapper.py` | home_seg (YOLO11n-seg) + mask 深度 → 地圖座標 |
| `src/scene_graph_pkg/scene_graph_pkg/scene_graph_node.py` | 合併、空間關係、查詢、存檔 |
| `src/scene_graph_pkg/sim/make_home_world.py` | **產生** `home.sdf`：要改格局/家具改這裡再執行 |
| `src/scene_graph_pkg/sim/worlds/home.sdf` | 家庭場景（自動產生，不要手改） |
| `src/scene_graph_pkg/sim/worlds/home_objects.json` | 家具真實位置（評估用） |
| `src/scene_graph_pkg/sim/models/sg_robot/` | 車子模型（從 nav_sim 的 my_robot 改：加 RGB-D 相機、光達 8 m） |
| `src/scene_graph_pkg/config/slam_home.yaml` | slam_toolbox 參數 |
| `src/scene_graph_pkg/config/mapping.rviz` | RViz 畫面設定 |

改了 `sim/` 或 `launch/` 之後要重新編譯：

```bash
colcon build --symlink-install --packages-select scene_graph_pkg     # 在專案資料夾下
```

### 換家具 / 改格局

編輯 `src/scene_graph_pkg/sim/make_home_world.py` 裡的 `WALLS`、`FURNITURE`，然後：

```bash
python3 src/scene_graph_pkg/sim/make_home_world.py && colcon build --symlink-install --packages-select scene_graph_pkg
```

家具從 [Gazebo Fuel](https://app.gazebosim.org/fuel/models) 拿（第一次會下載到 `~/.gz/fuel`）。
`label` 填 `CLASSES` 裡的類別名，其他的填 `''`（不偵測、評估時跳過）。

---

## Topics

| Topic | 型別 | 來源 → 去向 |
|---|---|---|
| `/scan` | LaserScan | Gazebo → slam_toolbox |
| `/odom`, `/tf` | Odometry, TF | Gazebo DiffDrive → slam_toolbox、object_mapper |
| `/cmd_vel` | Twist | teleop / home_tour → Gazebo |
| `/camera/image`, `/camera/depth_image`, `/camera/camera_info` | Image, CameraInfo | Gazebo → object_mapper |
| `/map` | OccupancyGrid | slam_toolbox → RViz、map_saver |
| `/scene_graph/detections` | String (JSON) | object_mapper → scene_graph_node |
| `/scene_graph/debug_image/compressed` | CompressedImage | object_mapper → RViz（YOLO 框 + 距離） |
| `/scene_graph/json` | String (JSON) | scene_graph_node → 任何人（1 Hz） |
| `/scene_graph/markers` | MarkerArray | scene_graph_node → RViz |
| `/scene_graph/query` → `/scene_graph/query_result` | String | 語義查詢；回答車子的問題也用 `/scene_graph/query` |
| `/scene_graph/dialog` | String (JSON) | scene_graph_node → 對話視窗：車子說的話、問題和選項 |
| `/scene_graph/save` | String | 任意內容 → 立即存檔 |
| `/goal_pose` | PoseStamped | scene_graph_node → navigator（物體的位置，不是停車點） |
| `/plan`, `/scene_graph/nav_status` | Path, String | navigator 的路線與狀態 |
| `/scene_graph/stop` | String | 任意內容 → 停車 |

## 場景圖 JSON 格式

```json
{
  "frame_id": "map",
  "map_yaml": ".../maps/home_map.yaml",
  "objects": [
    {"id": 3, "label": "vase", "position": [3.12, 3.25, 0.0], "confidence": 0.91, "hits": 41}
  ],
  "relations": [
    {"subject": 3, "relation": "near", "object": 7, "distance": 1.6},
    {"subject": 3, "relation": "closest_to", "object": 7, "distance": 1.6}
  ]
}
```

## 目前效果與已知限制

見 [docs/SCENE_GRAPH_PIPELINE.md](docs/SCENE_GRAPH_PIPELINE.md) 第 5、6 節（踩過的坑、下一步）。
各次實驗結果在 `data/runs/`。
