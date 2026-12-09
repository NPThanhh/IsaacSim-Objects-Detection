# Giải Phẫu Chi Tiết Hàm Thưởng (Reward Functions) Trong `tasks/manager_based`

Tài liệu này **bỏ qua toàn bộ phần bối cảnh phần cứng, băng chuyền và cấu hình khớp nối**, chỉ tập trung giải phẫu chuyên sâu vào **bản thân công thức toán học và luồng logic của hàm thưởng** trong hai module:

1. **Hàm thưởng chuẩn (Mục tiêu tĩnh)**: `compute_pnp_rotate_release_reward` trong [pickandplacerl/mdp/rewards.py](file:///home/npthanh/My_Project_VsCode/IsaacSim-Objects-Detection/PickAndPlaceRL/source/PickAndPlaceRL/PickAndPlaceRL/tasks/manager_based/pickandplacerl/mdp/rewards.py#L35-L130)
2. **Hàm thưởng mở rộng (Mục tiêu di động)**: `compute_dynamic_conveyor_pnp_reward` trong [dynamic_conveyor_pnp/mdp/rewards.py](file:///home/npthanh/My_Project_VsCode/IsaacSim-Objects-Detection/PickAndPlaceRL/source/PickAndPlaceRL/PickAndPlaceRL/tasks/manager_based/dynamic_conveyor_pnp/mdp/rewards.py#L36-L141)

---

## 1. Tư Duy Cốt Lõi: Cơ Chế Ghi Đè Phân Tầng (`torch.where` Monotonic Override)

### 1.1. Tại sao KHÔNG cộng dồn các hàm thưởng con?
Nếu viết hàm thưởng theo kiểu cộng tuyến tính truyền thống:

$$R = r_{\text{reach}} + r_{\text{grasp}} + r_{\text{lift}} + r_{\text{to\_target}} + r_{\text{release}}$$

thì ngay khoảnh khắc mở kẹp ở đích để nhả vật, biến `is_grasped` chuyển từ `True` $\rightarrow$ `False` làm mất trắng toàn bộ điểm $r_{\text{grasp}}$ (và thường cả $r_{\text{lift}}$). Tổng điểm bị tụt đột ngột tạo thành **Vách đá hàm thưởng (Reward Cliff)** $\rightarrow$ mạng RL học mẹo **giữ chặt vật lơ lửng tại đích đến hết giờ** thay vì nhả vật.

### 1.2. Giải pháp: Thang điểm ghi đè một chiều `[0.00 → 10.00]`
Hàm thưởng trong dự án được viết dưới dạng **chuỗi `torch.where` ghi đè nối tiếp nhau**. Khi đạt điều kiện của giai đoạn sau, điểm của giai đoạn mới **thay thế hoàn toàn** điểm của giai đoạn trước, và cận dưới của giai đoạn sau **luôn cao hơn cận trên của giai đoạn trước**:

```python
reward = stage_1_reach_and_squeeze                             # [0.00 -> 2.20]
reward = torch.where(is_grasped, stage_2_3_lift_move, reward)  # [2.25 -> 5.85)  ghi đè Stage 1
reward = torch.where(at_target_zone, stage_4_release, reward)  # [6.10 -> 8.95)  ghi đè Stage 2 & 3
reward = torch.where(is_released_cleanly, stage_5_up, reward)  # [9.10 -> 10.00] ghi đè Stage 4
```

```mermaid
flowchart LR
    S1A["Stage 1a<br/>Tiếp cận + Mở kẹp<br/>0.00 → 1.65"] --> S1B["Stage 1b<br/>Vào lòng kẹp + Đóng<br/>1.65 → 2.20"]
    S1B -->|"+0.05 bậc nhảy<br/>(is_grasped)"| S2["Stage 2<br/>Nhấc vật lên cao<br/>2.25 → 4.40"]
    S2 -->|"h > 1.5 cm"| S3["Stage 3<br/>Đưa qua Waypoint tới đích<br/>4.25 → 5.85"]
    S3 -->|"+0.35 bậc nhảy<br/>(at_target_zone)"| S4["Stage 4<br/>Dừng hẳn + Mở kẹp<br/>6.10 → 8.95"]
    S4 -->|"+0.15 bậc nhảy<br/>(is_released_cleanly)"| S5["Stage 5<br/>Rút đầu kẹp lên cao<br/>9.10 → 10.00"]
```

**Hai điểm mấu chốt của thiết kế này:**
1. **Không bao giờ bị tụt điểm khi chuyển pha**: Ví dụ đang ở cuối Stage 3 (tối đa $\approx 5.75$ khi đứng yên tại đích), vừa lọt vào `at_target_zone` là điểm nhảy lên tối thiểu `6.10`.
2. **Stage 4 và Stage 5 KHÔNG cần `is_grasped = True`**: Điều kiện vào Stage 4 chỉ xét vị trí vật `at_target_zone`. Nhờ vậy, khi mở kẹp làm `is_grasped` về `False`, robot **không bị rớt ngược về Stage 1** mà còn được cộng thêm tới `+1.40` điểm mở kẹp!

---

## 2. Giải Phẫu Hàm Thưởng 1: `compute_pnp_rotate_release_reward` (`pickandplacerl`)

Mã nguồn: [pickandplacerl/mdp/rewards.py](file:///home/npthanh/My_Project_VsCode/IsaacSim-Objects-Detection/PickAndPlaceRL/source/PickAndPlaceRL/PickAndPlaceRL/tasks/manager_based/pickandplacerl/mdp/rewards.py#L35-L130)

### 2.1. Bảng ý nghĩa các biến đầu vào của hàm thưởng

| Biến đầu vào | Kích thước | Ý nghĩa toán học / vật lý |
| :--- | :---: | :--- |
| `tcp_pos` | `(N, 3)` | Tọa độ $(x, y, z)$ của tâm đầu kẹp (TCP — điểm giữa hai đầu ngón kẹp) |
| `tcp_z_axis` | `(N, 3)` | Vector đơn vị trục $Z$ của đầu kẹp. Khi kẹp chúc thẳng đứng từ trên xuống thì `tcp_z_axis = [0, 0, -1]` |
| `finger_width` | `(N,)` | Tổng độ mở giữa 2 ngón kẹp, nằm trong đoạn `[0.00, 0.08] m` (`0 cm` = đóng khít, `8 cm` = mở hết cỡ) |
| `cos_opposing` | `(N,)` | $\cos$ góc tạo bởi 2 vector từ tâm vật tới ngón trái và ngón phải: $\cos(\vec{p}_{\text{left}} - \vec{p}_{\text{cube}}, \vec{p}_{\text{right}} - \vec{p}_{\text{cube}})$. Bằng `-1.0` khi tâm vật nằm thẳng hàng chính giữa 2 ngón |
| `cube_pos` | `(N, 3)` | Tọa độ $(x, y, z)$ tâm khối lập phương (`cube_size` $\approx 0.04025\text{ m}$) |
| `cube_lin_vel` | `(N, 3)` | Vận tốc dài $(v_x, v_y, v_z)$ của vật ($\text{m/s}$) |
| `cube_ang_vel` | `(N, 3)` | Vận tốc góc $(\omega_x, \omega_y, \omega_z)$ của vật ($\text{rad/s}$) |
| `target_pos` | `(N, 3)` | Tọa độ tâm vùng đích cần đặt vật tới |
| `gripper_cmd` | `(N,)` | Lệnh điều khiển kẹp từ mạng Policy: `< 0` là ra lệnh **đóng**, `>= 0` là ra lệnh **mở** |
| `is_grasped` | `(N,)` | Cờ logic xác nhận đã kẹp chắc vật (xem Mục 2.2) |
| `table_pick_z` | `float` | Độ cao $z$ ban đầu của tâm vật khi nằm yên tại điểm gắp ($\approx 0.0201\text{ m}$) |
| `lift_clear_z` | `float` | Độ cao cần nhấc thêm so với mặt đặt (`0.100 m` = `10 cm`) |

---

### 2.2. Hai bộ lọc điều kiện nền

#### (a) Hệ số giữ đầu kẹp chúc thẳng đứng (`upright_factor`)
```python
cos_tilt = torch.clamp(-tcp_z_axis[:, 2], min=0.0, max=1.0)
upright_factor = cos_tilt ** 2
```
- Nếu đầu kẹp nghiêng góc $\theta$ so với phương thẳng đứng hướng xuống, thì $-z_{\text{tcp}, z} = \cos\theta$:
  - Nghiêng $0^\circ$ (thẳng đứng chuẩn): `upright_factor = 1.00` (nhận 100% điểm).
  - Nghiêng $15^\circ$: `upright_factor = 0.93`.
  - Nghiêng $30^\circ$: `upright_factor = 0.75`.
  - Nghiêng $45^\circ$: `upright_factor = 0.50` (mất nửa số điểm!).
  - Nghiêng $\ge 90^\circ$ (ngửa ngang/ngửa lên): `upright_factor = 0.00`.

#### (b) Điều kiện xác nhận kẹp thật (`is_grasped` — [utils.py](file:///home/npthanh/My_Project_VsCode/IsaacSim-Objects-Detection/PickAndPlaceRL/source/PickAndPlaceRL/PickAndPlaceRL/tasks/manager_based/pickandplacerl/mdp/utils.py#L124-L157))
Để chống việc robot khép sẵn ngón rồi lấy má ngoài ủi trượt vật mà vẫn được tính là "đã kẹp", `is_grasped` chỉ bằng `True` khi thỏa **cả 4 điều kiện cùng lúc**:
1. **Đầu kẹp sát tâm vật**: $\|p_{\text{tcp}} - p_{\text{cube}}\|_2 < 0.042\text{ m}$.
2. **Hai ngón kẹp kẹp từ hai phía đối diện**: `cos_opposing < -0.50` (góc giữa 2 ngón nhìn từ tâm vật $> 120^\circ$).
3. **Độ mở ngón vừa khít thân vật**: `cube_size - 0.010 < finger_width < cube_size * 1.45` (với vật `4.02 cm` $\rightarrow$ độ mở phải nằm trong `3.02 cm .. 5.84 cm`; loại trừ cả kẹp đóng rỗng `< 2 cm` lẫn kẹp đang mở toang `> 6.5 cm`).
4. **Đang chủ động ra lệnh đóng**: `gripper_cmd < 0.0`.

---

### 2.3. Chi tiết từng Giai đoạn (Stage 1a $\rightarrow$ Stage 5)

#### Giai đoạn 1a & 1b: Tiếp cận vật & Siết ngón kẹp (`[0.00 → 2.20]`)

```python
grasp_anchor = torch.stack([cube_pos[:, 0], cube_pos[:, 1], cube_pos[:, 2] + 0.002], dim=-1)
diff_tcp = tcp_pos - grasp_anchor
d_tcp_cube = torch.linalg.norm(diff_tcp, dim=-1)
xy_tcp_cube = torch.linalg.norm(diff_tcp[:, :2], dim=-1)
z_tcp_cube = torch.abs(tcp_pos[:, 2] - cube_pos[:, 2])

r_reach = 1.30 * (1.0 - torch.tanh(5.0 * d_tcp_cube))
open_ratio = torch.clamp(finger_width / 0.08, 0.0, 1.0)

in_jaw_box = (xy_tcp_cube < 0.020) & (z_tcp_cube < 0.016) & (cos_opposing < -0.55)
squeeze_denom = max(0.08 - cube_size, 0.01)
close_progress = 1.0 - torch.clamp((finger_width - cube_size) / squeeze_denom, 0.0, 1.0)
actively_closing_f = (gripper_cmd < 0.0).float()

r_grip_stage1 = torch.where(
    in_jaw_box,
    0.35 + 0.20 * actively_closing_f + 0.35 * actively_closing_f * close_progress,
    0.35 * open_ratio,
)
reward = (r_reach + r_grip_stage1) * upright_factor
```

**Phân tích từng thành phần:**

1. **Điểm ngắm `grasp_anchor` cộng thêm `+0.002 m` (`2 mm`) theo trục $Z$**:
   Nhắm cao hơn tâm vật `2 mm` để đầu ngón kẹp không đâm sượt xuống mặt phẳng bên dưới gây kẹt ma sát.

2. **Hàm thưởng khoảng cách `r_reach`**:
   $$r_{\text{reach}} = 1.30 \cdot \big(1 - \tanh(5.0 \cdot d)\big)$$
   Hàm $1 - \tanh(5d)$ mịn, bị chặn trong $(0, 1]$ và có đạo hàm tăng mạnh khi tiến gần vật:

   | Khoảng cách $d$ | $5.0 \cdot d$ | $\tanh(5.0 \cdot d)$ | Điểm `r_reach` |
   | :---: | :---: | :---: | :---: |
   | `0.50 m` (`50 cm`) | `2.50` | `0.987` | **`0.017`** |
   | `0.20 m` (`20 cm`) | `1.00` | `0.762` | **`0.310`** |
   | `0.10 m` (`10 cm`) | `0.50` | `0.462` | **`0.699`** |
   | `0.05 m` (`5 cm`) | `0.25` | `0.245` | **`0.982`** |
   | `0.02 m` (`2 cm`) | `0.10` | `0.100` | **`1.170`** |
   | `0.00 m` (`0 cm`) | `0.00` | `0.000` | **`1.300`** |

3. **Tách đôi hành vi kẹp `r_grip_stage1` bằng hộp `in_jaw_box`**:
   - **Khi CHƯA lọt vào lòng kẹp (`Stage 1a` — `in_jaw_box = False`)**:
     $$r_{\text{grip\_stage1}} = 0.35 \cdot \frac{w_{\text{finger}}}{0.08}$$
     - Mở hết cỡ (`8 cm` $\rightarrow$ `open_ratio = 1.0`): được `+0.35` $\rightarrow$ tổng tối đa $1.30 + 0.35 = \mathbf{1.65}$.
     - Nếu đóng kẹp sớm khi đang lao tới (`open_ratio = 0`): mất trắng `0.35` điểm và không bao giờ thỏa được `cos_opposing < -0.55` để vào Stage 1b.
   - **Khi vật ĐÃ nằm gọn giữa 2 ngón mở (`Stage 1b` — `in_jaw_box = True`: lệch ngang `< 2.0 cm`, lệch cao `< 1.6 cm`, đối xứng `cos < -0.55`)**:
     $$r_{\text{grip\_stage1}} = 0.35 + 0.20 \cdot \mathbb{I}(\text{cmd} < 0) + 0.35 \cdot \mathbb{I}(\text{cmd} < 0) \cdot \text{close\_progress}$$
     - **Tại sao giữ nguyên hằng số nền `0.35`?** Vì ở cuối Stage 1a robot đang mở rộng ngón và nhận `0.35 * 1.0 = 0.35`. Giữ nền `0.35` đảm bảo ngay khi khép ngón (`open_ratio` giảm), robot **không bị mất khoản `0.35` đã có**!
     - **Tại sao tách `0.20 * closing` và `0.35 * closing * close_progress`?** Do quán tính cơ học, từ lúc mạng phát lệnh `cmd < 0` đến lúc 2 ngón thực sự di chuyển từ `8 cm` khép chạm mặt vật `4 cm` mất vài bước thời gian:
       - Vừa phát lệnh `cmd < 0` (ngón chưa kịp khép, `close_progress = 0`): thưởng nóng ngay **`+0.20`** để củng cố hành động bấm đóng.
       - Khi 2 ngón khép dần từ `0.08 m` về `cube_size` (`close_progress` chạy từ `0.0 → 1.0`): thưởng tuyến tính thêm **`+0.35`** nữa.
     - Tổng đỉnh Stage 1b: $(1.30 + 0.35 + 0.20 + 0.35) \times 1.0 = \mathbf{2.20}$.

---

#### Giai đoạn 2 & 3: Nhấc vật dốc đứng & Đưa qua Waypoint trên cao (`[2.25 → 5.85)`)

Kích hoạt ghi đè ngay khi `is_grasped = True`:

```python
height_above_pick = torch.clamp(cube_pos[:, 2] - table_pick_z, min=0.0)
lift_progress = 0.60 * torch.tanh(22.0 * height_above_pick) + 0.40 * torch.clamp(
    height_above_pick / lift_clear_z, 0.0, 1.0
)
up_vel_bonus = torch.where(
    height_above_pick < 0.07,
    0.30 * torch.clamp(cube_lin_vel[:, 2] / 0.15, 0.0, 1.0),
    torch.zeros_like(height_above_pick),
)

xy_dist_target = torch.linalg.norm(cube_pos[:, :2] - target_pos[:, :2], dim=-1)
desired_z = torch.where(xy_dist_target > 0.06, target_pos[:, 2] + lift_clear_z, target_pos[:, 2])
waypoint_pos = torch.stack([target_pos[:, 0], target_pos[:, 1], desired_z], dim=-1)

d_cube_waypoint = torch.linalg.norm(cube_pos - waypoint_pos, dim=-1)
r_transport = 1.0 - torch.tanh(3.0 * d_cube_waypoint)
transport_gate = torch.clamp((height_above_pick - 0.015) / 0.045, 0.0, 1.0)

stage_grasp_transport = (
    2.25
    + up_vel_bonus
    + (1.85 * lift_progress + 1.65 * transport_gate * r_transport) * (0.80 + 0.20 * upright_factor)
)
reward = torch.where(is_grasped, stage_grasp_transport, reward)
```

**Phân tích sâu từng ý đồ toán học:**

1. **Điểm nền `2.25` (chống "cắm trại" tại chỗ)**:
   - Đỉnh Stage 1b là `2.20`, vừa kẹp thành công nhảy lên `2.25` (chỉ hơn đúng `+0.05`).
   - Nếu cho điểm nền quá cao (ví dụ `4.0`), robot sẽ kẹp chặt vật rồi nằm im luôn dưới thấp để ăn điểm an toàn. Ở đây muốn lên `4.10` bắt buộc phải **nhấc vật lên cao**.

2. **Hàm nhấc kép `lift_progress` (kết hợp `tanh` dốc + tuyến tính)**:
   $$\text{lift\_progress} = 0.60 \cdot \tanh(22.0 \cdot h) + 0.40 \cdot \text{clamp}\!\left(\frac{h}{0.10},\; 0,\; 1\right)$$
   - Nhánh `0.60 * tanh(22h)` có hệ số `22.0` rất lớn $\rightarrow$ chỉ cần nhấc nhích nhẹ `1–3 cm` khỏi mặt đặt là điểm tăng vọt ngay lập tức, giúp PPO rất dễ phát hiện hướng đi lên trong lúc khám phá ngẫu nhiên.
   - Nhưng `tanh(22h)` bão hòa sớm sau `6–7 cm`, nên nhánh thứ hai `0.40 * (h / 0.10)` giữ đạo hàm dương đều đặn kéo vật lên trọn vẹn `10 cm`:

   | Độ cao nhấc $h$ | $0.60 \cdot \tanh(22h)$ | $0.40 \cdot (h / 0.10)$ | `lift_progress` | Điểm nhấc `1.85 * lift_progress` |
   | :---: | :---: | :---: | :---: | :---: |
   | `0.00 m` (`0 cm`) | `0.000` | `0.000` | `0.000` | **`+0.000`** |
   | `0.01 m` (`1 cm`) | `0.130` | `0.040` | `0.170` | **`+0.314`** |
   | `0.03 m` (`3 cm`) | `0.347` | `0.120` | `0.467` | **`+0.864`** |
   | `0.06 m` (`6 cm`) | `0.520` | `0.240` | `0.760` | **`+1.406`** |
   | `0.10 m` (`10 cm`) | `0.585` | `0.400` | `0.985` | **`+1.823`** |

3. **Thưởng vận tốc bứt lên `up_vel_bonus` (`[0, +0.30]`)**:
   Khi vật còn thấp ($h < 7\text{ cm}$), nếu vật có vận tốc đi lên $v_z > 0$ (tối đa ở $0.15\text{ m/s}$), cộng thưởng tức thời tới `+0.30` để tạo lực kéo dứt khoát tách vật khỏi bề mặt, sau khi qua `7 cm` thì tắt về `0` để không khuyến khích hất tung vật lên trời.

4. **Quỹ đạo hình chữ $\Pi$ tự động qua `waypoint_pos` & `transport_gate`**:
   - **Cổng khóa độ cao `transport_gate`**:
     $$\text{transport\_gate} = \text{clamp}\!\left(\frac{h - 0.015}{0.045},\; 0,\; 1\right)$$
     - Khi $h \le 1.5\text{ cm}$: `transport_gate = 0` $\rightarrow$ di chuyển ngang lúc này **không được cộng bất kỳ điểm `r_transport` nào** (cấm kéo lê vật).
     - Từ $1.5\text{ cm} \rightarrow 6.0\text{ cm}$: mở dần từ `0.0` lên `1.0`.
   - **Đổi độ cao mục tiêu `desired_z` theo khoảng cách ngang `xy_dist_target`**:
     - Khi còn cách tâm đích $> 6\text{ cm}$ theo phương ngang: điểm hút là **điểm lơ lửng trên cao** `[target_x, target_y, target_z + 0.10]`.
     - Ngay khi vật đã bay vào vùng trụ thẳng đứng bán kính $\le 6\text{ cm}$ phía trên đích: `desired_z` sập xuống đúng `target_z`, kéo vật **hạ thẳng đứng từ trên xuống**!
   - **Hàm khoảng cách vận chuyển**: $r_{\text{transport}} = 1 - \tanh(3.0 \cdot \|p_{\text{cube}} - p_{\text{waypoint}}\|_2)$ (hệ số `3.0` thoải hơn hệ số `5.0` của Stage 1 để có đạo hàm dẫn đường ngay cả khi điểm gắp cách điểm đặt `0.6–0.7 m`).

5. **Tại sao nới lỏng hệ số nghiêng thành `(0.80 + 0.20 * upright_factor)`?**
   Ở Stage 1 ta nhân thẳng `upright_factor`, nhưng ở Stage 2–3 chỉ phạt tối đa 20% nếu nghiêng. Lý do: khi vận chuyển nhanh trên không trung, đầu kẹp có thể hơi nghiêng tạm thời; nếu nhân thẳng `upright_factor` làm điểm Stage 2 tụt xuống `< 2.20` (thấp hơn Stage 1b), robot sẽ tưởng mở kẹp ra lời hơn! Giữ nền `2.25` nằm ngoài tích số đảm bảo `stage_grasp_transport >= 2.25` trong mọi tư thế.

---

#### Giai đoạn 4: Vào vùng đích, Hãm đứng yên & Mở kẹp (`[6.10 → 8.95)`)

Kích hoạt ghi đè khi vật lọt vào hộp đích `at_target_zone`:

```python
at_target_zone = (xy_dist_target < 0.035) & (torch.abs(cube_pos[:, 2] - target_pos[:, 2]) < 0.016)

speed = torch.linalg.norm(cube_lin_vel, dim=-1) + 0.2 * torch.linalg.norm(cube_ang_vel, dim=-1)
r_static = 1.0 - torch.tanh(8.0 * speed)
r_ungrasp = 0.5 * open_ratio + 0.5 * (~is_grasped).float()

stage_release = 6.10 + 1.45 * r_static + 1.40 * (r_static > 0.70).float() * r_ungrasp
reward = torch.where(at_target_zone, stage_release, reward)
```

**Phân tích cơ chế chống ném vật & khuyến khích nhả kẹp:**

1. **Điều kiện vào cổng `at_target_zone`**:
   Sai số ngang $< 3.5\text{ cm}$ và sai số độ cao $< 1.6\text{ cm}$ quanh `target_pos`. Cận dưới `6.10` cao hơn đỉnh tĩnh của Stage 3 ($2.25 + 1.85 + 1.65 = 5.75$) một bậc nhảy **`+0.35`**.

2. **Đo độ đứng yên `r_static` (kết hợp cả tịnh tiến lẫn tự quay)**:
   $$s = \|v_{\text{cube}}\|_2 + 0.2 \cdot \|\omega_{\text{cube}}\|_2, \qquad r_{\text{static}} = 1 - \tanh(8.0 \cdot s)$$
   Hệ số `8.0` rất nhạy với chuyển động nhỏ:

   | Tốc độ tổng hợp $s$ | $\tanh(8.0 \cdot s)$ | `r_static` | Điểm hãm `1.45 * r_static` | Cho phép ăn thưởng mở kẹp (`r_static > 0.70`)? |
   | :---: | :---: | :---: | :---: | :---: |
   | `0.50 m/s` (quăng nhanh) | `0.999` | `0.001` | `+0.001` | **KHÔNG** |
   | `0.15 m/s` (còn trôi) | `0.834` | `0.166` | `+0.241` | **KHÔNG** |
   | `0.05 m/s` (`5 cm/s`) | `0.380` | `0.620` | `+0.899` | **KHÔNG** |
   | **`0.0387 m/s` (`~3.9 cm/s`)** | `0.300` | **`0.700`** | `+1.015` | **Ngưỡng bắt đầu mở khóa** |
   | `0.01 m/s` (`1 cm/s`) | `0.080` | `0.920` | `+1.334` | **CÓ (`+1.40 * r_ungrasp`)** |
   | `0.00 m/s` (đứng im) | `0.000` | `1.000` | `+1.450` | **CÓ (`+1.40 * r_ungrasp`)** |

3. **Khóa liên động `(r_static > 0.70)` trước khi thưởng `r_ungrasp`**:
   - Giải bất phương trình $1 - \tanh(8s) > 0.70 \iff s < \frac{\text{arctanh}(0.30)}{8} \approx 0.0387\text{ m/s}$.
   - Nghĩa là nếu robot vung tay quăng vật bay ngang qua vùng đích ($s > 3.9\text{ cm/s}$) và mở kẹp giữa không trung, hệ số `(r_static > 0.70)` bằng **`0`**, nó không nhận được xu nào từ việc mở kẹp và ngay sau đó vật lăn ra ngoài hộp đích làm rớt điểm!
   - Ngược lại, khi đã hạ êm và hãm vật chậm dưới `3.9 cm/s`:
     - Bấm lệnh mở kẹp (`gripper_cmd >= 0` làm `~is_grasped = True`): ăn ngay $1.40 \times 0.5 = \mathbf{+0.70}$ điểm!
     - Hai ngón giãn rộng dần ra `8 cm` (`open_ratio → 1.0`): ăn tiếp tối đa $\mathbf{+0.70}$ điểm nữa!
   - Đỉnh Stage 4 đạt: $6.10 + 1.45 + 1.40 = \mathbf{8.95}$.

---

#### Giai đoạn 5: Nhả sạch & Rút thẳng đầu kẹp lên cao (`[9.10 → 10.00]`)

Kích hoạt ghi đè khi xác nhận đã nhả vật hoàn hảo (`is_released_cleanly`):

```python
is_released_cleanly = at_target_zone & (~is_grasped) & (speed < 0.035) & (finger_width > 0.065)
retract_height = torch.clamp((tcp_pos[:, 2] - (target_pos[:, 2] + 0.02)) / 0.08, 0.0, 1.0)
stage_retract = 9.10 + 0.90 * retract_height
reward = torch.where(is_released_cleanly, stage_retract, reward)

task_completed = is_released_cleanly & (retract_height > 0.60)
```

- **4 điều kiện `is_released_cleanly`**: Vật vẫn nằm yên trong `at_target_zone` + đã bỏ kẹp `~is_grasped` + gần như bất động tuyệt đối (`speed < 0.035`) + 2 ngón đã mở rộng `> 6.5 cm` (tách hẳn khỏi 2 mặt bên của khối `4.02 cm`).
- **Thưởng rút thẳng lên `retract_height`**:
  - Tính từ mốc `target_z + 2 cm` lên tới `target_z + 10 cm` (hành trình rút `8 cm`):
  - Càng rút thẳng đầu kẹp lên cao khỏi vật vừa đặt, điểm càng tiến từ `9.10` đến điểm tuyệt đối **`10.00`**, giữ đầu kẹp treo yên phía trên cho tới hết episode mà không quệt tay làm xê dịch vật.

---

## 3. Giải Phẫu Hàm Thưởng 2: `compute_dynamic_conveyor_pnp_reward` (`dynamic_conveyor_pnp`)

Mã nguồn: [dynamic_conveyor_pnp/mdp/rewards.py](file:///home/npthanh/My_Project_VsCode/IsaacSim-Objects-Detection/PickAndPlaceRL/source/PickAndPlaceRL/PickAndPlaceRL/tasks/manager_based/dynamic_conveyor_pnp/mdp/rewards.py#L36-L141)

Hàm thưởng này giữ nguyên bộ khung 5 giai đoạn ghi đè `[0.00 → 10.00]` ở Phần 2, nhưng sửa đổi công thức ở **Stage 1a** và **Stage 1b** để giải quyết bài toán **vật thể đang trôi liên tục với vận tốc $\vec{v}_{\text{cube}} \neq 0$**:

### 3.1. Thay đổi 1 — Stage 1a: Đón đầu tương lai `0.12s` & Độ cao tiếp cận 2 nấc (`[0.00 → 1.65)`)

```python
lead_xy = cube_pos[:, :2] + 0.12 * cube_lin_vel[:, :2]
lead_xy = torch.stack(
    [lead_xy[:, 0].clamp(0.36, 0.62), lead_xy[:, 1].clamp(-0.28, 0.28)],
    dim=-1,
)
xy_dist_lead = torch.linalg.norm(tcp_pos[:, :2] - lead_xy, dim=-1)
desired_reach_z = torch.where(xy_dist_lead > 0.14, table_pick_z + 0.10, cube_pos[:, 2] + 0.002)
lead_anchor = torch.stack([lead_xy[:, 0], lead_xy[:, 1], desired_reach_z], dim=-1)

d_tcp_lead = torch.linalg.norm(tcp_pos - lead_anchor, dim=-1)
r_reach = 1.30 * (1.0 - torch.tanh(4.5 * d_tcp_lead))
```

1. **Điểm ngắm đón đầu `lead_xy` (`+0.12 s`)**:
   $$\text{lead\_xy} = p_{\text{cube}, xy} + 0.12 \cdot v_{\text{cube}, xy}$$
   - Nếu nhắm thẳng vào vị trí hiện tại $p_{\text{cube}, xy}$, do độ trễ di chuyển của đầu kẹp, khi kẹp hạ xuống tới nơi thì vật đã trôi đi mất (luôn đuổi hụt phía sau đuôi vật).
   - Cộng thêm $0.12 \cdot v_{\text{cube}, xy}$ (kẹp biên an toàn trong hộp $x \in [0.36, 0.62], y \in [-0.28, 0.28]$) dịch điểm hút **về phía trước hướng di chuyển của vật**, dạy đầu kẹp lao tới chặn đầu quỹ đạo.
2. **Độ cao tiếp cận 2 nấc `desired_reach_z`**:
   - Khi khoảng cách ngang tới điểm đón còn xa (`xy_dist_lead > 0.14 m`): ép điểm ngắm ở độ cao `table_pick_z + 0.10 m` (di chuyển trên không trung).
   - Chỉ khi đã áp sát điểm đón trong bán kính `<= 0.14 m`: mới hạ điểm ngắm xuống `cube_z + 0.002 m` để chụp vật từ trên xuống.
3. **Hệ số `tanh(4.5 * d_tcp_lead)`**: Giảm nhẹ từ `5.0` xuống `4.5` để vùng hút rộng hơn một chút khi điểm đón liên tục dịch chuyển.

---

### 3.2. Thay đổi 2 — Stage 1b: Thưởng khớp vận tốc ngang `r_vel_match` (`[1.65 → 2.25]`)

```python
in_jaw_box = (xy_tcp_cube < 0.022) & (z_tcp_cube < 0.018) & (cos_opposing < -0.50)

vel_err_xy = torch.linalg.norm(tcp_lin_vel[:, :2] - cube_lin_vel[:, :2], dim=-1)
r_vel_match = torch.exp(-5.0 * vel_err_xy)

r_grip_stage1 = torch.where(
    in_jaw_box,
    0.35 + 0.15 * r_vel_match + 0.18 * actively_closing_f + 0.27 * actively_closing_f * close_progress,
    0.35 * open_ratio,
)
```

- **Ý nghĩa của `r_vel_match`**:
  $$e_{v, xy} = \|v_{\text{tcp}, xy} - v_{\text{cube}, xy}\|_2, \qquad r_{\text{vel\_match}} = e^{-5.0 \cdot e_{v, xy}}$$
  Nếu đầu kẹp đứng yên ($v_{\text{tcp}, xy} = 0$) rồi bấm đóng ngón khi vật đang trôi ngang, vật sẽ va vào ngón kẹp gây trượt hoặc bật văng ra ngoài. Thành phần `0.15 * r_vel_match` thưởng thêm khi **đầu kẹp lướt ngang cùng vận tốc với vật** ngay trong lúc siết ngón:

  | Độ lệch vận tốc ngang $e_{v, xy}$ | $\exp(-5.0 \cdot e_{v, xy})$ | Điểm cộng `0.15 * r_vel_match` |
  | :---: | :---: | :---: |
  | `0.00 m/s` (đồng tốc hoàn hảo) | `1.000` | **`+0.150`** |
  | `0.05 m/s` | `0.779` | **`+0.117`** |
  | `0.10 m/s` | `0.607` | **`+0.091`** |
  | `0.20 m/s` | `0.368` | **`+0.055`** |
  | `0.50 m/s` (lệch tốc lớn) | `0.082` | **`+0.012`** |

- **Phân bổ lại trọng số Stage 1b**:
  `0.35` (nền bảo toàn mở kẹp) + `0.15` (khớp vận tốc) + `0.18` (phát lệnh đóng) + `0.27` (tiến độ khép sát vật) = **`0.95`** $\rightarrow$ tổng đỉnh Stage 1b bằng $1.30 + 0.95 = \mathbf{2.25}$.

---

### 3.3. Bảng đối chiếu các hệ số điều chỉnh còn lại giữa 2 hàm thưởng

| Thành phần công thức | Hàm thưởng 1 (`pickandplacerl`) | Hàm thưởng 2 (`dynamic_conveyor_pnp`) | Lý do khác biệt |
| :--- | :--- | :--- | :--- |
| **Đỉnh Stage 1b** | `2.20` | `2.25` | Có thêm phần thưởng khớp vận tốc `r_vel_match` |
| **Điểm nền Stage 2** | `2.25` | `2.30` | Duy trì đúng khoảng cách `+0.05` trên đỉnh Stage 1b |
| **Hệ số `lift_progress` & `lift_clear_z`** | `1.85` & `0.10 m` | `1.80` & `0.11 m` | Giữ nguyên trần tĩnh Stage 3 ở mức `5.75` (`2.25+1.85+1.65 = 2.30+1.80+1.65 = 5.75`) |
| **Hộp `in_jaw_box` (`xy` / `z` / `cos`)** | `< 2.0 cm` / `< 1.6 cm` / `< -0.55` | `< 2.2 cm` / `< 1.8 cm` / `< -0.50` | Nới nhẹ dung sai hình học khi bắt vật đang chuyển động (`cube_size = 4.68 cm`) |
| **Hộp đích `at_target_zone` (`xy` / `z`)** | `< 3.5 cm` / `< 1.6 cm` | `< 3.8 cm` / `< 1.8 cm` | Tương ứng với kích thước khối vật lớn hơn (`4.68 cm` so với `4.02 cm`) |
| **Ngưỡng mở ngón Stage 5 (`finger_width`)** | `> 0.065 m` | `> 0.067 m` | Đảm bảo 2 ngón tách hẳn khỏi khối `4.68 cm` trước khi rút lên |

---

## 4. Phần Bù Tổng Hàm Thưởng: Các Khoản Phạt Đi Kèm (`RewardsCfg`)

Ngoài hàm thưởng chính phân tầng có trọng số `weight = +1.0` ở trên, tổng hàm thưởng mỗi bước còn trừ đi các khoản phạt nhỏ để ổn định quá trình học:

$$R_{\text{total}} = +1.0 \cdot R_{\text{staged}} - 0.003 \cdot r_{\text{action\_rate}} - 0.0005 \cdot r_{\text{vel}} - 0.002 \cdot r_{\text{posture}} - 5.0 \cdot r_{\text{fail}}$$

1. **`r_action_rate` (`weight = -0.003`)**: $\|a_{t, \text{arm}} - a_{t-1, \text{arm}}\|_2^2$ — Phạt sự thay đổi đột ngột của lệnh điều khiển giữa 2 bước liên tiếp (làm mượt quỹ đạo). **Quan trọng**: Công thức cắt bỏ phần tử cuối `action[:, :-1]`, tức **không phạt lệnh đóng/mở kẹp** để robot thoải mái đóng/mở dứt khoát mà không sợ tốn điểm.
2. **`r_vel` (`weight = -0.0005`) & `r_posture` (`weight = -0.002`)**: Khoản phạt điều hòa nhỏ tránh vung quá tốc độ hoặc vặn xoắn tư thế quá mức.
3. **`r_fail` (`weight = -5.0`)**: Phạt nặng `-5.0` tại bước kết thúc sớm nếu thất bại:
   - Với `pickandplacerl`: khi làm rơi vật xuống dưới mặt phẳng cho phép (`z < -0.05 m`).
   - Với `dynamic_conveyor_pnp`: khi làm rơi vật (`z < -0.05 m`) **hoặc** bỏ lỡ để vật trôi vượt qua giới hạn gắp (`y > 0.42 m` mà vẫn `~is_grasped`).


---

## 5. Bộ Biểu Đồ Trực Quan Hóa & Thực Nghiệm Đối Chứng 3 Kiến Trúc

### 5.1. So sánh không gian 3D mặt cắt dọc: Cộng tự do vs. Khóa tương lai vs. Bậc thang ghi đè
![Đối chiếu 3 bản đồ nhiệt không gian](./fig1_spatial_heatmaps_3way.png)

### 5.2. Hiện tượng Sụt hố phần thưởng (Reward Cliff) so với Bậc thang đơn điệu `[0 → 10]`
![So sánh Reward Cliff và Staged Override](./fig2_reward_cliff_3way.png)

### 5.3. Chi tiết 4 hàm `tanh()` điều khiển chuyển tiếp từng giai đoạn (Stage 1 → Stage 4)
![Biểu đồ 4 hàm tanh từng giai đoạn](./tanh_stages_overview.png)

### 5.4. Cấu tạo hàm nhấc kép, Cổng khóa chống kéo lê & Khớp vận tốc băng chuyền động
![Hàm nhấc kép và khớp vận tốc](./fig4_mechanics_and_dynamic.png)

### 5.5. Kết quả huấn luyện thực tế trên TensorBoard (2000 vòng lặp, 2048 môi trường song song)
![Đường cong huấn luyện đối chứng 3 phương pháp](./fig3_ablation_training_curves.png)

### 5.6. Toàn cảnh chi tiết từng thực nghiệm riêng lẻ
- **Thực nghiệm 1 — Cộng tích lũy tự do (`additive_pnp` → Kẹt mép bàn `0.0%`)**:
  ![Giải phẫu Additive Collapse](./additive_reward_collapse_overview.png)
- **Thực nghiệm 2 — Cộng có khóa pha tương lai (`gated_additive_pnp` → Ngậm chặt vật ở đích `0.0%`)**:
  ![Giải phẫu Gated Additive Collapse](./gated_additive_collapse_overview.png)
- **Phương pháp đề xuất — Bậc thang ghi đè đơn điệu (`pickandplacerl` → Thành công `99.2%`)**:
  ![Toàn cảnh Bậc thang Ghi đè](./reward_functions_overview.png)
