# Tài Liệu Ngữ Cảnh & Thiết Kế Chuẩn: RL Pick-and-Place Xoay Ngang 90° Và Nhả Vật (Release)

> **Mục đích tài liệu**: Đóng gói toàn bộ phân tích chuyên sâu về lý do thất bại của các thiết kế RL do AI sinh tự động (ChatGPT, Claude, Gemini, Eureka...) và kiến trúc thiết kế MDP chuẩn công nghiệp (tổng hợp từ **NVIDIA Isaac Lab, UCSD ManiSkill3, Stanford Robosuite, UC Berkeley SERL**) cho bài toán **Gắp Cube ở vị trí A (`+X`) $\rightarrow$ Quay ngang $90^\circ$ sang vị trí đích B (`+Y`) $\rightarrow$ Hạ êm, Mở kẹp (Release) & Rút tay lên (Retract)**.
> Tài liệu này dùng làm ngữ cảnh nền (Context Handoff) để triển khai hoặc tinh chỉnh trực tiếp trong dự án `Robot_Mimic` / `IsaacSim-Objects-Detection`.

---

## 1. Bối Cảnh Bài Toán Trong Dự Án Hiện Tại

- **Hệ thống mục tiêu**: Cánh tay **Franka Emika Panda** (7 DOF + 2 finger joints) trong **Isaac Sim 6.0 / Isaac Lab 3.0**.
- **Đặc thù hình học & động học**:
  - **Vùng Pick (Bàn trước / Băng tải — hướng `+X`)**: Khối lập phương (`cube`, cạnh $\sim 4\text{ cm}$) nằm trong vùng trước mặt robot (`x ~ 0.35..0.65 m`, `y ~ -0.12..0.12 m`).
  - **Vùng Place & Release (Bàn bên cạnh — hướng `+Y`, lệch góc $\approx 90^\circ$)**: Mặt bàn đích (ví dụ `TARGET_XY = [0.00, 0.46]`, `SIDE_TABLE_TOP_Z = 0.048 m`).
  - **Chu trình hoàn chỉnh của 1 pha**: `Reach` $\rightarrow$ `Grasp` $\rightarrow$ `Lift` $\rightarrow$ `Rotate 90° & Transport` $\rightarrow$ `Lower to Target` $\rightarrow$ `Static & Release (Open Gripper)` $\rightarrow$ `Retract Up (+Z)`.
- **Liên kết tài liệu sẵn có trong repo**:
  - Tổng quan pipeline Mimic & BC-RNN: [PROJECT_HANDOFF.md](file:///home/npthanh/My_Project_VsCode/Robot_Mimic/PROJECT_HANDOFF.md)
  - Tổng hợp hướng tiếp cận & video mẫu: [RL_PICK_PLACE_SURVEY_AND_VIDEOS.md](file:///home/npthanh/My_Project_VsCode/Robot_Mimic/RL_PICK_PLACE_SURVEY_AND_VIDEOS.md)
  - Bộ điều khiển thực thi băng tải hiện tại: [franka_policy_controller.py](file:///home/npthanh/My_Project_VsCode/Robot_Mimic/IsaacSim-Objects-Detection/franka_policy_controller.py)

---

## 2. Phân Tích Gốc Rễ: Tại Sao Các Thiết Kế RL Do "AI Gen" Đều Thất Bại?

Khi yêu cầu LLM viết code môi trường và hàm thưởng RL cho bài toán *Pick $\rightarrow$ Quay sang Target $\rightarrow$ Release* (hoặc dùng các vòng lặp tự sinh hàm thưởng như Eureka mà không có ràng buộc chặt), mô hình RL thường rơi vào **6 cái bẫy Toán học & Vật lý** sau:

### 2.1. Bẫy "Cộng Tuyến Tính Hàm Thưởng" $\rightarrow$ Kẹt Cực Trị Ngậm Chặt Vật (Holding Local Optimum)
- **Mẫu lỗi phổ biến do AI sinh ra**:
  $$R = w_1 r_{\text{reach}} + w_2 \cdot \mathbb{I}_{\text{grasped}} + w_3 r_{\text{lift}} + w_4 r_{\text{to\_target}} + w_5 r_{\text{release}}$$
- **Cơ chế sập**: Suốt quá trình gắp và quay $90^\circ$ sang đích, mạng Critic $V(s)$ gán giá trị rất cao cho trạng thái `is_grasped = True`. Ngay khoảnh khắc mở ngón kẹp ở đích để nhận $r_{\text{release}}$, cờ `is_grasped` sập về `0` làm mất tức khắc khoản thưởng $w_2$ (và cả $r_{\text{lift}}$ nếu bị nhân với `is_grasped`), đồng thời đối mặt rủi ro cube nảy lệch làm giảm $r_{\text{to\_target}}$.
- **Biểu hiện**: Xuất hiện "vách đá hàm thưởng" (**Reward Cliff**). Thuật toán PPO hội tụ vào chiến thuật **ngậm chặt cube lơ lửng ngay trên tâm vùng đích cho đến hết giờ**.

### 2.2. Nghịch Lý Kết Thúc Sớm (Early Termination / Bellman Paradox)
- **Mẫu lỗi phổ biến**: Cho điểm thưởng dense dương mỗi bước (ví dụ $+5.0/\text{step}$ khi cầm vật sát đích) và cài đặt `terminated = True` ngay khi `(dist < 0.03) & gripper_open` kèm `success_bonus = +20.0`.
- **Cơ chế sập**: Nếu robot tới đích ở step 100 trên tổng 300 steps:
  - Mở kẹp kết thúc ngay $\rightarrow$ nhận $+20.0$ rồi dừng cuộc chơi.
  - Cố tình **không mở kẹp** để kéo dài episode thêm 200 steps $\rightarrow$ tích lũy $200 \times 5.0 = +1000.0$ điểm!
- **Biểu hiện**: Mạng Policy chủ động né tránh việc hoàn thành bước mở kẹp cuối cùng để "cày" điểm thưởng dense.

### 2.3. Gian Lận Lực Ly Tâm Khi Quay $90^\circ$: Ném Vật Thay Vì Đặt (Centrifugal Throwing Hack)
- **Đặc thù vật lý khi quay ngang**: Xoay cánh tay $90^\circ$ từ hướng `+X` sang `+Y` với cánh tay đòn $\sim 0.5\text{ m}$ tạo ra vận tốc tiếp tuyến và lực ly tâm lớn ở đầu kẹp.
- **Mẫu lỗi phổ biến**: Chỉ thưởng theo khoảng cách `-dist(cube, target)` và thưởng mở kẹp khi `dist < threshold` mà không ràng buộc vận tốc vật thể.
- **Biểu hiện**: Robot vung mạnh cánh tay lấy đà rồi **mở kẹp sớm giữa không trung** để quăng (flick/throw) cục cube bay lướt qua vùng đích. Cube lọt vào bán kính đích với kẹp đang mở $\rightarrow$ ăn điểm thưởng dù ngay sau đó văng khỏi bàn.

### 2.4. Định Nghĩa `is_grasped` Ngây Thơ $\rightarrow$ Đẩy Trượt Hoặc Kẹp Lệch Một Bên
- **Mẫu lỗi phổ biến**: `is_grasped = (norm(eef_pos - cube_pos) < 0.03) & (finger_pos < 0.025)`.
- **Biểu hiện**: Robot khép chặt ngón kẹp ngay từ đầu rồi dí má ngoài của kẹp sát vào cạnh cube để **ủi/gạt trượt cube**, hoặc hai ngón kẹp ép cùng một bên mặt cube. Điều kiện logic vẫn trả về `True` dù chưa từng nhấc được vật đúng chuẩn.

### 2.5. Suy Sụp Entropy Của Ngón Kẹp (Gripper Exploration Collapse)
- **Cơ chế sập**: Trong PPO liên tục ($\mathcal{N}(\mu, \sigma)$), suốt hàng trăm vòng lặp đầu khi cánh tay mới học tiếp cận và nhấc vật, việc mở kẹp làm rơi vật (mất điểm) và đổi chiều liên tục bị phạt bởi `action_rate_l2`.
- **Biểu hiện**: Độ lệch chuẩn $\sigma_{\text{gripper}}$ co nhỏ về gần `0`, khóa cứng đầu ra ở trạng thái đóng. Khi cánh tay đưa được vật tới bàn bên ở giai đoạn sau, mạng không còn đủ nhiễu thăm dò (exploration noise) để tình cờ mở kẹp đúng khoảnh khắc chạm bàn.

### 2.6. Suy Biến Động Học & Xoắn Cổ Tay Khi Quay Góc Lớn $90^\circ$ (Wrist Wind-up & Tilted EEF)
- **Mẫu lỗi phổ biến**: Sao chép nguyên cấu hình của bài `Lift` (chỉ nhấc thẳng tại chỗ) sang bài xoay $90^\circ$ mà không có ràng buộc hướng thẳng đứng của kẹp (`top-down alignment`) hoặc điều hòa không gian rỗng (`null-space regularization`).
- **Biểu hiện**: Các khớp cổ tay ($J_4, J_6, J_7$) trôi dạt chạm giới hạn khớp cứng (`joint_limits`) trong lúc xoay $90^\circ$, làm kẹp bị nghiêng $30^\circ\text{–}45^\circ$ khi hạ xuống bàn đích $\rightarrow$ lúc mở kẹp một bên ngón quệt làm lật hoặc bắn khối vuông.

*(Phụ chú với hướng **Generative Imitation Learning** như Diffusion Policy / BC-RNN thuần túy: Tại pha hạ vật chờ mở kẹp, vận tốc bằng $0$ khiến chuỗi nhiều frame liên tiếp có trạng thái gần như giống hệt nhau — gây hiện tượng **Causal Confusion** khiến mạng đứng im không nhả hoặc mở kẹp sớm khi chưa chạm mặt bàn, đòi hỏi phải bọc thêm State Machine hoặc hậu kiểm như trong `franka_policy_controller.py`).*

---

## 3. Kiến Trúc Thiết Kế RL Chuẩn Công Nghiệp (Best-Practice MDP Design)

Để huấn luyện hội tụ ổn định gần $100\%$ bằng PPO (`rsl_rl` hoặc `skrl`, `num_envs = 4096`), hệ thống cần tuân thủ **6 trụ cột thiết kế** dưới đây:

### 3.1. Hàm Thưởng Bậc Thang Đơn Điệu Ghi Đè (Strictly Monotonic Staged Override Reward)
Áp dụng nguyên lý của **ManiSkill3 (`StackCube-v1` / `PlaceSphere-v1`)**: Không cộng tuyến tính tự do, mà phân chia thành **5 bậc thang nối tiếp** sao cho **sàn điểm (floor) của pha sau luôn cao hơn trần điểm (ceiling) của pha trước**, dùng phép ghi đè có điều kiện (`torch.where`):

| Giai đoạn (Stage) | Điều kiện kích hoạt (Gate) | Dải điểm thưởng | Mục tiêu vật lý chính |
| :--- | :--- | :---: | :--- |
| **1. Reach & Pre-Open** | Mặc định từ đầu episode | $[0.0, 2.0)$ | Đưa TCP sát tâm cube + giữ ngón kẹp mở rộng khi còn cách $> 2.5\text{ cm}$ + giữ kẹp chúc thẳng đứng. |
| **2. Grasp & Lift** | `is_grasped == True` | $[2.0, 3.5)$ | Nhấc cube thẳng đứng khỏi mặt bàn Pick vượt độ cao an toàn (`lift_clear_z`). |
| **3. Rotate & Waypoint Transport** | `is_grasped & lifted` | $[3.5, 5.8)$ | Xoay ngang $90^\circ$ đưa cube tới điểm **Waypoint cao phía trên ô đích** trước, khi `xy_dist < 6 cm` mới hạ xuống cao độ mặt bàn đích. |
| **4. Static & Ungrasp (Release)** | `at_target_zone == True` | **$[6.0, 9.0)$** | **Ngắt bỏ hoàn toàn phụ thuộc `is_grasped`!** Chỉ thưởng khi cube đứng yên (`r_static`) VÀ ngón kẹp mở rộng dứt khoát (`r_ungrasp`). |
| **5. Safe Retract & Hold** | `is_released_cleanly == True` | **$[9.0, 10.0]$** | Rút thẳng đầu kẹp lên cao $+8\text{ cm}$ phía trên vật vừa đặt và giữ yên cho đến hết episode. |

#### Mẫu Hàm Thưởng PyTorch Chuẩn Hóa (Sẵn Sàng Đưa Vào `source/mdp/rewards.py`):
```python
import torch

def compute_pnp_rotate_release_reward(
    tcp_pos: torch.Tensor,         # (N, 3) Tọa độ điểm giữa 2 đầu ngón kẹp (TCP)
    tcp_z_axis: torch.Tensor,      # (N, 3) Vector trục Z của EEF trong hệ tọa độ gốc
    finger_width: torch.Tensor,    # (N,)   Tổng độ mở 2 ngón kẹp Franka, thuộc [0.0, 0.08] (m)
    cube_pos: torch.Tensor,        # (N, 3) Tọa độ tâm Cube
    cube_lin_vel: torch.Tensor,    # (N, 3) Vận tốc dài của Cube (m/s)
    cube_ang_vel: torch.Tensor,    # (N, 3) Vận tốc góc của Cube (rad/s)
    target_pos: torch.Tensor,      # (N, 3) Tọa độ tâm đích đặt trên mặt bàn B
    is_grasped: torch.Tensor,      # (N,)   Bool tensor kiểm tra kẹp thật sự từ Contact Sensor
    table_pick_z: float = 0.020,
    lift_clear_z: float = 0.100,
) -> torch.Tensor:
    # 0. Hệ số giữ kẹp chúc thẳng đứng (Top-Down Alignment: trục Z của kẹp hướng xuống [0, 0, -1])
    cos_tilt = torch.clamp(-tcp_z_axis[:, 2], min=0.0, max=1.0)
    upright_factor = cos_tilt ** 2

    # --- STAGE 1: REACH & MỞ SẴN KẸP [0.0 -> 2.0) ---
    d_tcp_cube = torch.linalg.norm(tcp_pos - cube_pos, dim=-1)
    r_reach = 1.5 * (1.0 - torch.tanh(5.0 * d_tcp_cube))
    pre_open = torch.where(d_tcp_cube > 0.025, torch.clamp(finger_width / 0.08, 0.0, 1.0), 1.0)
    reward = (r_reach + 0.4 * pre_open) * upright_factor

    # --- STAGE 2 & 3: GRASP -> LIFT -> XOAY 90° QUA WAYPOINT TRÊN CAO [2.0 -> 5.8) ---
    xy_dist_target = torch.linalg.norm(cube_pos[:, :2] - target_pos[:, :2], dim=-1)
    # Khi còn cách đích > 6cm theo phương ngang, ép đi ở độ cao an toàn (target_z + lift_clear_z)
    desired_z = torch.where(xy_dist_target > 0.06, target_pos[:, 2] + lift_clear_z, target_pos[:, 2])
    waypoint_pos = torch.stack([target_pos[:, 0], target_pos[:, 1], desired_z], dim=-1)

    lift_progress = torch.clamp((cube_pos[:, 2] - table_pick_z) / lift_clear_z, 0.0, 1.0)
    d_cube_waypoint = torch.linalg.norm(cube_pos - waypoint_pos, dim=-1)
    r_transport = 1.0 - torch.tanh(4.0 * d_cube_waypoint)

    stage_grasp_transport = 2.0 + 1.5 * lift_progress + 2.3 * (lift_progress > 0.6).float() * r_transport
    reward = torch.where(is_grasped, stage_grasp_transport * upright_factor, reward)

    # --- STAGE 4: AT TARGET -> ĐỨNG YÊN & NHẢ KẸP (RELEASE) [6.0 -> 9.0) ---
    at_target_zone = (xy_dist_target < 0.030) & (torch.abs(cube_pos[:, 2] - target_pos[:, 2]) < 0.015)

    # Chống quăng/ném vật: Cube phải giảm tốc về gần 0 trước khi điểm mở kẹp được kích hoạt mạnh
    speed = torch.linalg.norm(cube_lin_vel, dim=-1) + 0.2 * torch.linalg.norm(cube_ang_vel, dim=-1)
    r_static = 1.0 - torch.tanh(8.0 * speed)

    open_ratio = torch.clamp(finger_width / 0.08, 0.0, 1.0)
    r_ungrasp = 0.5 * open_ratio + 0.5 * (~is_grasped).float()

    # Sàn 6.0 > Trần 5.8 của Stage 3 -> Bắt buộc mạng RL phải nhả kẹp để nhảy bậc thưởng!
    stage_release = 6.0 + 1.5 * r_static + 1.4 * (r_static > 0.7).float() * r_ungrasp
    reward = torch.where(at_target_zone, stage_release, reward)

    # --- STAGE 5: RETRACT THẲNG ĐỨNG LÊN AN TOÀN [9.0 -> 10.0] ---
    is_released_cleanly = at_target_zone & (~is_grasped) & (speed < 0.03) & (finger_width > 0.065)
    retract_height = torch.clamp((tcp_pos[:, 2] - (target_pos[:, 2] + 0.02)) / 0.08, 0.0, 1.0)
    stage_retract = 9.0 + 1.0 * retract_height
    reward = torch.where(is_released_cleanly, stage_retract, reward)

    return reward
```
*(Kết hợp thêm phạt điều hòa rất nhỏ: `action_rate_l2 = -0.01 * ||a_t - a_{t-1}||^2` và `joint_vel_l2 = -0.0005 * ||dq||^2` để chuyển động mượt không rung lắc).*

---

### 3.2. Xác Định `is_grasped` Chuẩn Vật Lý (Chống Gạt Vật)
Sử dụng một trong hai phương pháp:
1. **Phương pháp chuẩn nhất (Dùng `ContactSensorCfg` của Isaac Lab)**:
   - Khai báo cảm biến tiếp xúc trên `panda_leftfinger` và `panda_rightfinger` có `filter_prim_paths_expr` trỏ tới Cube.
   - `is_grasped = (||F_left|| > 0.5 N) & (||F_right|| > 0.5 N) & (dot(F_left, F_right) < 0.0)`. Đảm bảo hai ngón đang tạo cặp lực kẹp đối xứng ngược chiều nhau lên thân khối vuông.
2. **Phương pháp hình học nhẹ GPU (Không cần Contact Sensor)**:
   - Với khối cạnh $4\text{ cm}$: `is_grasped = (d_tcp_cube < 0.022) & (cos_angle(p_left - cube_pos, p_right - cube_pos) < -0.75) & (0.032 < finger_width < 0.044)`. (Loại bỏ hoàn toàn trường hợp bóp kẹp rỗng `finger_width < 0.01` rồi lấy mũi kẹp ủi vật).

---

### 3.3. Quy Tắc Thiết Kế `Terminations` (Không Bị Lỗi Trốn Đích)
- **KHÔNG kết thúc sớm (`terminated = False`) khi đặt thành công!** Giữ episode chạy đủ `max_episode_length` (ví dụ `200–250 steps` ở tần số điều khiển `20–50 Hz`).
  - Khi hoàn tất Stage 5, robot giữ yên tay ở trên cao sẽ nhận đều đặn mức thưởng trần **$+10.0/\text{step}$** cho toàn bộ số bước còn lại $\rightarrow$ khuyến khích hoàn thành càng nhanh càng tốt VÀ tự động học cách đứng im an toàn sau khi rút tay lên.
- **Chỉ bật `terminated = True` cho các lỗi hỏng hoàn toàn**:
  - Khối vuông rơi khỏi bàn (`cube_pos[:, 2] < -0.05`) kèm phạt `-5.0`.

---

### 3.4. Thiết Kế Không Gian Hành Động (Action Space) Khi Xoay $90^\circ$
- **Chiều Gripper (`action[-1]`)**: Luôn dùng **Binary Gripper Action** (`act[-1] >= 0.0` $\rightarrow$ mở tối đa `0.04`, `act[-1] < 0.0` $\rightarrow$ đóng hết lực `0.0`). Cách này giúp hội tụ bước nhả kẹp nhanh gấp $3\text{–}5$ lần so với điều khiển vị trí ngón liên tục và tránh kẹt mép cube.
- **Chiều Cánh Tay (7 khớp hoặc 6D Pose)**:
  - **Lựa chọn A — `JointPositionActionCfg` tương đối quanh tư thế trung gian (`elbow-up`)**: Tốc độ mô phỏng cao nhất trên `4096 envs`, không có điểm kỳ dị Jacobian. Cần đặt góc khởi tạo khớp $J_7$ ở giữa miền giới hạn $[-2.89, +2.89]$ để xoay $90^\circ$ thoải mái và thêm phạt nhẹ kéo các khớp thừa về tư thế chuẩn.
  - **Lựa chọn B — `DifferentialIKActionCfg` (`IK-Rel`, Damped Least Squares $\lambda = 0.05$)**: Rất trực quan để giữ hướng `top-down`, dễ đồng bộ với controller hiện tại trong dự án. Nên giảm hệ số scale của Roll/Pitch (`scale = [0.05, 0.05, 0.05, 0.02, 0.02, 0.08]`), ưu tiên dịch chuyển XYZ và xoay Yaw.

---

### 3.5. Không Gian Quan Sát (Observation Space) & Asymmetric Actor-Critic
Thiết kế theo tọa độ tương đối để chính sách tổng quát hóa tốt cho mọi ô gắp/đặt:
- **Actor Observations (Triển khai được ra thực tế)**:
  - `joint_pos_rel` (9), `joint_vel` (9)
  - `eef_pos` (3), `eef_quat` (4), `finger_width` (1)
  - `cube_pos` (3), `cube_quat` (4)
  - **`cube_pos - eef_pos` (3)** *(Vector dẫn đường tiếp cận gắp)*
  - **`target_pos - cube_pos` (3)** *(Vector dẫn đường xoay sang đích đặt)*
- **Critic Privileged Observations (Chỉ dùng lúc train trong Sim)**:
  - Cấp thêm cho mạng Critic: `cube_lin_vel` (3), `cube_ang_vel` (3), lực kẹp thực tế `contact_forces` (2), và cờ `is_grasped` (1). Nhờ vậy Critic ước lượng chính xác thời điểm vật đã chạm bàn êm ái để dẫn hướng cho Actor mở kẹp.

---

## 4. Ba Lộ Trình Huấn Luyện Thực Tế Khả Thi Nhất

1. **Lộ trình 1 — Pure RL PPO + Giáo trình Góc Quay (Angular Curriculum)** *(Chuẩn Isaac Lab + `rsl_rl`)*:
   - Không cần dữ liệu demo. Khởi đầu cho `target_pos` nằm lệch góc nhỏ ($15^\circ\text{–}30^\circ$) so với vùng Pick để robot học thông suốt chuỗi *Gắp $\rightarrow$ Hạ êm $\rightarrow$ Nhả kẹp $\rightarrow$ Rút lên* trong 500 vòng đầu. Khi tỉ lệ thành công $> 70\%$, tăng dần góc xoay của `target_pos` sang trọn vẹn $90^\circ$ trên bàn bên cạnh. Thời gian train điển hình: `1500–2500 iterations` (~15–25 phút với `4096 envs`).
2. **Lộ trình 2 — Giáo Trình Ngược (Mixed Reverse Curriculum)** *(Chuẩn BAIR / NVIDIA IndustReal)*:
   - Chia `4096 envs` thành 2 nhóm song song: **30% số env** reset ở trạng thái cube đã nằm sẵn trong kẹp ngay phía trên bàn đích $5\text{ cm}$ (ép học thao tác Hạ êm + Mở kẹp ngay từ iteration đầu tiên, triệt tiêu hoàn toàn lỗi mất entropy ngón kẹp); **70% số env** reset từ mặt bàn Pick như bình thường.
3. **Lộ trình 3 — Kết Hợp Dữ Liệu Mimic Sẵn Có Với RL (RLPD / Residual RL)** *(Chuẩn UC Berkeley HIL-SERL)*:
   - Tận dụng trực tiếp tập `generated_dataset.hdf5` hoặc mạng `BC-RNN` đã train trong `Robot_Mimic` làm **Base Policy**, sau đó chỉ huấn luyện một mạng **Residual PPO** nhỏ xuất phần bù $\Delta a_{\text{RL}}$ (biên độ nhỏ $\pm 2\text{ cm}$ và quyền quyết định thời điểm nhả kẹp). Giữ trọn vẹn quỹ đạo di chuyển mượt tự nhiên của con người đồng thời khắc phục triệt để sai số milimét lúc gắp và lúc nhả vật.

---

## 5. Checklist Kiểm Tra Nhanh Trước Khi Bấm Train RL

- [ ] **Không còn phép cộng tuyến tính `is_grasped` vào pha cuối**: Pha `Release` phải dùng `torch.where(at_target_zone, ...)` với sàn điểm cao hơn trần của pha `Transport`.
- [ ] **Có Waypoint độ cao an toàn (`target_z + 10 cm`)** khi `xy_dist > 6 cm` để cánh tay không quệt cạnh bàn lúc xoay ngang $90^\circ$.
- [ ] **Điểm mở kẹp (`r_ungrasp`) được khóa sau điều kiện đứng yên (`r_static > 0.7`)** để chặn đứng hành vi quăng/ném khối vuông bằng lực ly tâm.
- [ ] **Cờ `is_grasped` kiểm tra lực đối xứng 2 ngón (hoặc khoảng mở hợp lệ quanh khối)** thay vì chỉ đo khoảng cách đầu kẹp.
- [ ] **Hành động kẹp là nhị phân (Binary Open/Close)** và **không ngắt `terminated = True` sớm** khi vừa thả vật xong.
