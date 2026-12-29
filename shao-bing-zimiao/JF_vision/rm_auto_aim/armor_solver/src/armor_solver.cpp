// Created by Chengfu Zou
// Maintained by Chengfu Zou, Labor
// Copyright (C) FYT Vision Group. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "armor_solver/armor_solver.hpp"
// std
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
// ros2
#include <rcl_interfaces/msg/set_parameters_result.hpp>
// project
#include "armor_solver/armor_solver_node.hpp"
#include "rm_utils/logger/log.hpp"
#include "rm_utils/math/utils.hpp"

namespace fyt::auto_aim
{
Solver::Solver(std::weak_ptr<rclcpp::Node> n) : node_(n)
{
  auto node = node_.lock();

  shooting_range_w_ = node->declare_parameter("solver.shooting_range_width", 0.135);
  shooting_range_h_ = node->declare_parameter("solver.shooting_range_height", 0.135);
  max_fire_armor_angle_deg_ = node->declare_parameter("solver.max_fire_armor_angle_deg", 60.0);
  fire_hysteresis_scale_ = node->declare_parameter("solver.fire_hysteresis_scale", 1.25);
  if (!std::isfinite(shooting_range_w_) || shooting_range_w_ <= 0.0) {
    shooting_range_w_ = 0.135;
  }
  if (!std::isfinite(shooting_range_h_) || shooting_range_h_ <= 0.0) {
    shooting_range_h_ = 0.135;
  }
  if (!std::isfinite(max_fire_armor_angle_deg_)) {
    max_fire_armor_angle_deg_ = 60.0;
  }
  if (!std::isfinite(fire_hysteresis_scale_) || fire_hysteresis_scale_ < 1.0) {
    fire_hysteresis_scale_ = 1.0;
  }
  max_tracking_v_yaw_ = node->declare_parameter("solver.max_tracking_v_yaw", 6.0);
  center_exit_scale_ = node->declare_parameter("solver.center_exit_scale", 0.78);
  prediction_delay_ = node->declare_parameter("solver.prediction_delay", 0.0);
  first_shot_delay_ = node->declare_parameter("solver.first_shot_delay", -1.0);
  controller_delay_ = node->declare_parameter("solver.controller_delay", 0.0);
  muzzle_offset_ = node->declare_parameter("solver.muzzle_offset", 0.0);
  if (!std::isfinite(muzzle_offset_) || muzzle_offset_ < 0.0 || muzzle_offset_ > 0.6) {
    muzzle_offset_ = 0.0;
  }
  oblique_fire_shrink_ = node->declare_parameter("solver.oblique_fire_shrink", true);
  gimbal_lookahead_enabled_ = node->declare_parameter("solver.gimbal_lookahead_enabled", true);
  side_angle_ = node->declare_parameter("solver.side_angle", 15.0);
  min_switching_v_yaw_ = node->declare_parameter("solver.min_switching_v_yaw", 1.0);
  max_stamp_age_ = node->declare_parameter("solver.max_stamp_age", 0.35);
  max_flying_time_ = node->declare_parameter("solver.max_flying_time", 1.5);
  min_aim_distance_ = node->declare_parameter("solver.min_aim_distance", 0.25);
  min_xy_distance_ = node->declare_parameter("solver.min_xy_distance", 0.15);
  max_aim_yaw_error_deg_ = node->declare_parameter("solver.max_aim_yaw_error_deg", 90.0);
  max_acquire_yaw_step_deg_ = node->declare_parameter("solver.max_acquire_yaw_step_deg", 90.0);
  max_yaw_rate_deg_s_ = node->declare_parameter("solver.max_yaw_rate_deg_s", 540.0);
  max_pitch_rate_deg_s_ = node->declare_parameter("solver.max_pitch_rate_deg_s", 360.0);
  max_controller_lead_deg_ = node->declare_parameter("solver.max_controller_lead_deg", 12.0);
  if (!std::isfinite(max_controller_lead_deg_) || max_controller_lead_deg_ <= 0.0) {
    max_controller_lead_deg_ = 12.0;
  }
  yaw_limit_enabled_ = node->declare_parameter("solver.yaw_limit_enabled", false);
  min_yaw_deg_ = node->declare_parameter("solver.min_yaw_deg", -45.0);
  max_yaw_deg_ = node->declare_parameter("solver.max_yaw_deg", 45.0);
  if (
    !std::isfinite(min_yaw_deg_) || !std::isfinite(max_yaw_deg_) || min_yaw_deg_ < -180.0 ||
    max_yaw_deg_ > 180.0 || min_yaw_deg_ >= max_yaw_deg_) {
    FYT_WARN(
      "armor_solver", "Invalid solver yaw limits [%.2f, %.2f]; falling back to [-45, 45]",
      min_yaw_deg_, max_yaw_deg_);
    min_yaw_deg_ = -45.0;
    max_yaw_deg_ = 45.0;
  }

  std::string compenstator_type = node->declare_parameter("solver.compensator_type", "ideal");
  trajectory_compensator_ = CompensatorFactory::createCompensator(compenstator_type);
  trajectory_compensator_->iteration_times = node->declare_parameter("solver.iteration_times", 20);
  trajectory_compensator_->velocity = node->declare_parameter("solver.bullet_speed", 20.0);
  trajectory_compensator_->gravity = node->declare_parameter("solver.gravity", 9.8);
  trajectory_compensator_->resistance = node->declare_parameter("solver.resistance", 0.001);
  alpha = static_cast<float>(node->declare_parameter("filter.alpha", 0.1));
  max_alpha_ = static_cast<float>(node->declare_parameter("filter.max_alpha", 0.92));
  dynamic_filter_enabled_ = node->declare_parameter("filter.dynamic_alpha_enabled", true);
  manual_compensator_ = std::make_unique<ManualCompensator>();
  low_pass_filter = std::make_unique<LowPassFilter>(alpha);
  auto angle_offset = node->declare_parameter("solver.angle_offset", std::vector<std::string>{});
  if (!manual_compensator_->updateMapFlow(angle_offset)) {
    FYT_WARN("armor_solver", "Manual compensator update failed!");
  }

  // 通过参数回调缓存动态参数，消除 250Hz 定时器热路径上的重复 get_parameter 查表开销。
  param_cb_handle_ =
    node->add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter> & params) {
      rcl_interfaces::msg::SetParametersResult result;
      result.successful = true;
      bool next_yaw_limit_enabled = yaw_limit_enabled_;
      double next_min_yaw_deg = min_yaw_deg_;
      double next_max_yaw_deg = max_yaw_deg_;
      for (const auto & p : params) {
        const auto & name = p.get_name();
        if (
          name == "solver.yaw_limit_enabled" &&
          p.get_type() == rclcpp::ParameterType::PARAMETER_BOOL) {
          next_yaw_limit_enabled = p.as_bool();
          continue;
        }
        if (p.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE) continue;
        const double v = p.as_double();
        if (!std::isfinite(v)) {
          result.successful = false;
          result.reason = "Solver parameters must be finite";
          return result;
        }
        if (
          (name == "solver.shooting_range_width" || name == "solver.shooting_range_height") &&
          v <= 0.0) {
          result.successful = false;
          result.reason = "solver shooting_range_width/height must be positive";
          return result;
        }
        if (name == "solver.fire_hysteresis_scale" && v < 1.0) {
          result.successful = false;
          result.reason = "solver fire_hysteresis_scale must be >= 1.0";
          return result;
        }
        if (name == "solver.min_yaw_deg")
          next_min_yaw_deg = v;
        else if (name == "solver.max_yaw_deg")
          next_max_yaw_deg = v;
      }
      if (
        next_min_yaw_deg < -180.0 || next_max_yaw_deg > 180.0 ||
        next_min_yaw_deg >= next_max_yaw_deg) {
        result.successful = false;
        result.reason = "solver yaw limits must satisfy -180 <= min_yaw_deg < max_yaw_deg <= 180";
        return result;
      }
      yaw_limit_enabled_ = next_yaw_limit_enabled;
      min_yaw_deg_ = next_min_yaw_deg;
      max_yaw_deg_ = next_max_yaw_deg;

      for (const auto & p : params) {
        if (p.get_type() == rclcpp::ParameterType::PARAMETER_BOOL) {
          const auto & bname = p.get_name();
          if (bname == "solver.oblique_fire_shrink")
            oblique_fire_shrink_ = p.as_bool();
          else if (bname == "solver.gimbal_lookahead_enabled")
            gimbal_lookahead_enabled_ = p.as_bool();
          else if (bname == "filter.dynamic_alpha_enabled")
            dynamic_filter_enabled_ = p.as_bool();
          continue;
        }
        if (p.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE) continue;
        const double v = p.as_double();
        const auto & name = p.get_name();
        if (name == "solver.shooting_range_width" && v > 0.0)
          shooting_range_w_ = v;
        else if (name == "solver.shooting_range_height" && v > 0.0)
          shooting_range_h_ = v;
        else if (name == "solver.max_fire_armor_angle_deg")
          max_fire_armor_angle_deg_ = v;
        else if (name == "solver.fire_hysteresis_scale" && v >= 1.0)
          fire_hysteresis_scale_ = v;
        else if (name == "solver.max_tracking_v_yaw")
          max_tracking_v_yaw_ = v;
        else if (name == "solver.center_exit_scale" && v >= 0.3 && v <= 1.0)
          center_exit_scale_ = v;
        else if (name == "solver.prediction_delay")
          prediction_delay_ = v;
        else if (name == "solver.first_shot_delay")
          first_shot_delay_ = v;
        else if (name == "solver.controller_delay")
          controller_delay_ = v;
        else if (name == "solver.muzzle_offset" && v >= 0.0 && v <= 0.6)
          muzzle_offset_ = v;
        else if (name == "solver.max_controller_lead_deg" && v > 0.0 && v <= 45.0)
          max_controller_lead_deg_ = v;
        else if (name == "filter.alpha" && v >= 0.0 && v <= 1.0)
          alpha = static_cast<float>(v);
        else if (name == "filter.max_alpha" && v >= 0.0 && v <= 1.0)
          max_alpha_ = static_cast<float>(v);
        else if (name == "solver.side_angle")
          side_angle_ = v;
        else if (name == "solver.min_switching_v_yaw")
          min_switching_v_yaw_ = v;
        else if (name == "solver.min_xy_distance" && v > 0.0)
          min_xy_distance_ = v;
        else if (name == "solver.max_aim_yaw_error_deg" && v > 0.0 && v <= 180.0)
          max_aim_yaw_error_deg_ = v;
        else if (name == "solver.max_acquire_yaw_step_deg" && v > 0.0 && v <= 180.0)
          max_acquire_yaw_step_deg_ = v;
        else if (name == "solver.max_yaw_rate_deg_s" && v > 0.0)
          max_yaw_rate_deg_s_ = v;
        else if (name == "solver.max_pitch_rate_deg_s" && v > 0.0)
          max_pitch_rate_deg_s_ = v;
      }
      return result;
    });

  state = State::TRACKING_ARMOR;
  overflow_count_ = 0;
  transfer_thresh_ = 2;

  node.reset();
}

rm_interfaces::msg::GimbalCmd Solver::solve(
  const rm_interfaces::msg::Target & target, const rclcpp::Time & current_time,
  std::shared_ptr<tf2_ros::Buffer> tf2_buffer_)
{
  // Get current roll, yaw and pitch of gimbal
  try {
    auto gimbal_tf =
      tf2_buffer_->lookupTransform(target.header.frame_id, "aim_link", tf2::TimePointZero);
    auto msg_q = gimbal_tf.transform.rotation;

    tf2::Quaternion tf_q;
    tf2::fromMsg(msg_q, tf_q);
    const double q_norm = std::sqrt(
      tf_q.x() * tf_q.x() + tf_q.y() * tf_q.y() + tf_q.z() * tf_q.z() + tf_q.w() * tf_q.w());
    if (!std::isfinite(q_norm) || q_norm <= 1e-9) {
      throw std::runtime_error("Invalid gimbal TF quaternion");
    }
    tf_q /= q_norm;
    const tf2::Matrix3x3 rot(tf_q);
    const double fwd_x = rot[0][0];
    const double fwd_y = rot[1][0];
    const double fwd_z = rot[2][0];
    const double fwd_xy = std::hypot(fwd_x, fwd_y);
    if (!std::isfinite(fwd_xy) || fwd_xy < 0.1) {
      throw std::runtime_error("Gimbal TF near vertical gimbal lock");
    }
    double dummy_pitch = 0.0, dummy_yaw = 0.0;
    rot.getRPY(rpy_[0], dummy_pitch, dummy_yaw);
    // 用云台前向轴 +X 投影提取姿态，彻底避免近 ±90° 万向节锁下 getRPY 将 yaw 翻转 180°。
    rpy_[1] = std::atan2(fwd_z, fwd_xy);
    rpy_[2] = std::atan2(fwd_y, fwd_x);

    rclcpp::Time sample_time = current_time;
    if (gimbal_tf.header.stamp.sec != 0 || gimbal_tf.header.stamp.nanosec != 0) {
      sample_time = rclcpp::Time(gimbal_tf.header.stamp, current_time.get_clock_type());
    }
    if (
      has_last_gimbal_sample_ &&
      sample_time.get_clock_type() == last_gimbal_sample_time_.get_clock_type()) {
      const double tf_dt = (sample_time - last_gimbal_sample_time_).seconds();
      if (std::isfinite(tf_dt) && tf_dt >= 1e-3 && tf_dt <= 0.10) {
        const double raw_vyaw = std::clamp(
          angles::shortest_angular_distance(last_rpy_yaw_, rpy_[2]) / tf_dt, -12.0, 12.0);
        const double raw_vpitch = std::clamp((rpy_[1] - last_rpy_pitch_) / tf_dt, -8.0, 8.0);
        const double vel_alpha = 1.0 - std::exp(-tf_dt / 0.012);
        gimbal_vel_yaw_ += vel_alpha * (raw_vyaw - gimbal_vel_yaw_);
        gimbal_vel_pitch_ += vel_alpha * (raw_vpitch - gimbal_vel_pitch_);
      } else if (tf_dt > 0.10 || tf_dt < -1e-4) {
        gimbal_vel_yaw_ = 0.0;
        gimbal_vel_pitch_ = 0.0;
      }
    }
    has_last_gimbal_sample_ = true;
    last_rpy_yaw_ = rpy_[2];
    last_rpy_pitch_ = rpy_[1];
    last_gimbal_sample_time_ = sample_time;
  } catch (tf2::TransformException & ex) {
    FYT_ERROR("armor_solver", "{}", ex.what());
    throw ex;
  }

  // Validate target state
  const Eigen::Vector3d p0(target.position.x, target.position.y, target.position.z);
  const Eigen::Vector3d v_raw(target.velocity.x, target.velocity.y, target.velocity.z);
  if (
    !p0.allFinite() || !v_raw.allFinite() || !std::isfinite(target.yaw) ||
    !std::isfinite(target.v_yaw)) {
    throw std::runtime_error("Non-finite target state");
  }

  // 静止靶微抖动平滑死区 + 原地旋转假平动抑制：
  // 1) 模态 A (radius_1 == 0 三维板面直跟)：仅对 <0.06 m/s 微抖施加死区，>=0.20 m/s 移动靶/平移哨兵零衰减全量前推；
  // 2) 模态 B (radius_1 >= 0.18 确认旋转)：压制半径收敛期的残余小平动 (<0.30 m/s)，真实平移小陀螺 (>=0.65 m/s) 全量保留。
  const bool direct_plate_mode =
    (target.radius_1 < 1e-3 && std::abs(target.v_yaw) <= max_tracking_v_yaw_);
  const double r_nom = direct_plate_mode ? 0.0 : std::clamp(target.radius_1, 0.15, 0.35);
  const double v_xy_norm = v_raw.head<2>().norm();
  const double v_kin = v_xy_norm + r_nom * std::abs(target.v_yaw);
  const double u_kin = direct_plate_mode ? std::clamp((v_xy_norm - 0.06) / 0.14, 0.0, 1.0)
                                         : std::clamp((v_kin - 0.08) / 0.16, 0.0, 1.0);
  const double motion_scale = u_kin * u_kin * (3.0 - 2.0 * u_kin);

  double linear_scale = motion_scale;
  if (!direct_plate_mode && std::abs(target.v_yaw) > 1.8) {
    const double u_lin = std::clamp((v_xy_norm - 0.30) / 0.35, 0.0, 1.0);
    linear_scale *= u_lin * u_lin * (3.0 - 2.0 * u_lin);
  }
  const Eigen::Vector3d v_target(
    v_raw.x() * linear_scale, v_raw.y() * linear_scale, v_raw.z() * motion_scale);
  const double eff_v_yaw = target.v_yaw * motion_scale;

  // 1. 首发 / 连发发弹通道延迟平滑状态机 (T_shoot)
  const double cont_shoot_delay = std::clamp(prediction_delay_, -0.2, 0.5);
  const double init_shoot_delay = (std::isfinite(first_shot_delay_) && first_shot_delay_ >= 0.0)
                                    ? std::clamp(first_shot_delay_, 0.0, 0.5)
                                    : cont_shoot_delay;
  if (!last_fire_advice_ || !has_effective_shoot_delay_) {
    effective_shoot_delay_ = init_shoot_delay;
    has_effective_shoot_delay_ = true;
  } else {
    effective_shoot_delay_ += 0.25 * (cont_shoot_delay - effective_shoot_delay_);
  }
  const double shoot_delay = effective_shoot_delay_;

  // 2. 基于实际选定装甲板与枪口前伸距离的 3 次飞行时间迭代，精确解算命中时刻 t_hit 状态
  double flying_time = computeFlyingTimeFromMuzzle(p0);
  if (!std::isfinite(flying_time) || flying_time < 0.0) {
    throw std::runtime_error("Invalid flying time");
  }
  flying_time = std::clamp(flying_time, 0.0, max_flying_time_);
  const double stamp_age =
    std::clamp((current_time - rclcpp::Time(target.header.stamp)).seconds(), 0.0, max_stamp_age_);

  Eigen::Vector3d hit_center = p0;
  double hit_target_yaw = target.yaw;
  std::vector<Eigen::Vector3d> hit_armor_positions;
  int idx = 0;
  Eigen::Vector3d hit_armor_position = p0;
  for (int iter = 0; iter < 3; ++iter) {
    const double dt_hit = std::clamp(stamp_age + shoot_delay + flying_time, -0.2, 2.0);
    hit_center = p0 + dt_hit * v_target;
    hit_target_yaw = target.yaw + dt_hit * eff_v_yaw;
    hit_armor_positions = getArmorPositions(
      hit_center, hit_target_yaw, target.radius_1, target.radius_2, target.d_zc, target.d_za,
      target.armors_num);
    if (hit_armor_positions.empty()) {
      throw std::runtime_error("No armor positions available");
    }
    idx = direct_plate_mode
            ? 0
            : selectBestArmor(
                hit_armor_positions, hit_center, hit_target_yaw, eff_v_yaw, target.armors_num);
    hit_armor_position = hit_armor_positions.at(idx);
    const double next_fly = computeFlyingTimeFromMuzzle(hit_armor_position);
    if (!std::isfinite(next_fly) || next_fly < 0.0) {
      throw std::runtime_error("Invalid flying time");
    }
    flying_time = std::clamp(next_fly, 0.0, max_flying_time_);
  }

  // Initialize gimbal_cmd
  rm_interfaces::msg::GimbalCmd gimbal_cmd;
  gimbal_cmd.header = target.header;
  gimbal_cmd.header.stamp = current_time;
  gimbal_cmd.fire_advice = false;

  // 预测弹丸经过 T_shoot 真正离膛瞬间的物理枪口朝向
  const double lookahead_shoot = gimbal_lookahead_enabled_ ? std::max(0.0, shoot_delay) : 0.0;
  const double pred_gimbal_yaw =
    angles::normalize_angle(rpy_[2] + std::clamp(gimbal_vel_yaw_ * lookahead_shoot, -0.35, 0.35));
  const double pred_gimbal_pitch =
    rpy_[1] + std::clamp(gimbal_vel_pitch_ * lookahead_shoot, -0.25, 0.25);

  const double ctrl_dt = std::clamp(controller_delay_, -0.2, 0.5);
  const double max_lead_rad = max_controller_lead_deg_ * M_PI / 180.0;

  double cmd_yaw = 0.0;
  double cmd_pitch = 0.0;
  bool fire_on_hit = false;
  double los_ang_speed = 0.0;

  // 先执行单板追踪 <-> 中心锁状态机判定，使切换当拍立即进入新模式解算，避免多甩一拍旧模式角度。
  if (direct_plate_mode) {
    state = TRACKING_ARMOR;
    overflow_count_ = 0;
  } else if (state == TRACKING_ARMOR) {
    if (target.radius_1 >= 0.15 && std::abs(target.v_yaw) > 1.35 * max_tracking_v_yaw_) {
      state = TRACKING_CENTER;
      overflow_count_ = 0;
    } else {
      if (std::abs(target.v_yaw) > max_tracking_v_yaw_) {
        overflow_count_++;
      } else {
        overflow_count_ = 0;
      }
      if (overflow_count_ > transfer_thresh_) {
        state = TRACKING_CENTER;
        overflow_count_ = 0;
      }
    }
  } else {
    const double exit_v_yaw = max_tracking_v_yaw_ * std::clamp(center_exit_scale_, 0.3, 1.0);
    if (std::abs(target.v_yaw) < exit_v_yaw) {
      overflow_count_++;
    } else {
      overflow_count_ = 0;
    }
    if (overflow_count_ > transfer_thresh_) {
      state = TRACKING_ARMOR;
      overflow_count_ = 0;
    }
  }

  switch (state) {
    case TRACKING_ARMOR: {
      if (
        !hit_armor_position.allFinite() || hit_armor_position.norm() < min_aim_distance_ ||
        hit_armor_position.head<2>().norm() < min_xy_distance_) {
        throw std::runtime_error("No valid armor to shoot");
      }

      // (A) 命中参考角 (hit_yaw, hit_pitch)：仅含 stamp_age + T_shoot + t_fly + 弹道 + angle_offset，专供火控
      double hit_yaw_raw = 0.0, hit_pitch_raw = 0.0;
      calcYawAndPitch(hit_armor_position, rpy_, hit_yaw_raw, hit_pitch_raw);
      const auto angle_offset = manual_compensator_->angleHardCorrect(
        hit_armor_position.head(2).norm(), hit_armor_position.z());
      const double pitch_offset = angle_offset[0] * M_PI / 180.0;
      const double yaw_offset = angle_offset[1] * M_PI / 180.0;
      const double hit_yaw = angles::normalize_angle(hit_yaw_raw + yaw_offset);
      const double hit_pitch = hit_pitch_raw + pitch_offset;
      const double hit_distance = hit_armor_position.norm();
      gimbal_cmd.distance = hit_distance;

      bool armor_angle_ok = true;
      double oblique_cos = 1.0;
      if (target.armors_num > 0) {
        const double sight_yaw = std::atan2(hit_armor_position.y(), hit_armor_position.x());
        const double chosen_armor_yaw =
          hit_target_yaw +
          static_cast<double>(idx) * (2.0 * M_PI / static_cast<double>(target.armors_num));
        const double oblique_rad =
          std::abs(angles::shortest_angular_distance(sight_yaw, chosen_armor_yaw));
        if (max_fire_armor_angle_deg_ > 0.0 && max_fire_armor_angle_deg_ < 180.0) {
          armor_angle_ok = oblique_rad <= (max_fire_armor_angle_deg_ * M_PI / 180.0);
        }
        if (oblique_fire_shrink_) {
          oblique_cos = std::clamp(std::cos(oblique_rad), 0.35, 1.0);
        }
      }

      fire_on_hit = armor_angle_ok && isOnTarget(
                                        pred_gimbal_yaw, pred_gimbal_pitch, hit_yaw, hit_pitch,
                                        hit_distance, last_fire_advice_, oblique_cos);

      // (B) 云台驱控角 (cmd_yaw, cmd_pitch)：在命中参考角基础上独立叠加限幅后的 controller_delay_ 伺服超前；
      // 大角度捕获甩枪阶段(>6°)平滑衰减超前量，防止初锁未收敛速度在到位瞬间过冲摇晃。
      cmd_yaw = hit_yaw;
      cmd_pitch = hit_pitch;
      const double err_to_hit = std::abs(angles::shortest_angular_distance(rpy_[2], hit_yaw));
      const double slew_lead_scale = std::clamp(1.0 - (err_to_hit - 0.10) / 0.15, 0.0, 1.0);
      const double eff_ctrl_dt = ctrl_dt * slew_lead_scale;
      if (std::abs(eff_ctrl_dt) > 1e-6) {
        const Eigen::Vector3d cmd_center = hit_center + eff_ctrl_dt * v_target;
        const double cmd_target_yaw = hit_target_yaw + eff_ctrl_dt * eff_v_yaw;
        const auto cmd_armors = getArmorPositions(
          cmd_center, cmd_target_yaw, target.radius_1, target.radius_2, target.d_zc, target.d_za,
          target.armors_num);
        const auto & cmd_armor_pos = cmd_armors.at(idx);
        if (
          cmd_armor_pos.allFinite() && cmd_armor_pos.norm() >= min_aim_distance_ &&
          cmd_armor_pos.head<2>().norm() >= min_xy_distance_) {
          double raw_cmd_yaw = 0.0, raw_cmd_pitch = 0.0;
          calcYawAndPitch(cmd_armor_pos, rpy_, raw_cmd_yaw, raw_cmd_pitch);
          const double lead_yaw = std::clamp(
            angles::shortest_angular_distance(hit_yaw, raw_cmd_yaw + yaw_offset), -max_lead_rad,
            max_lead_rad);
          const double lead_pitch =
            std::clamp((raw_cmd_pitch + pitch_offset) - hit_pitch, -max_lead_rad, max_lead_rad);
          cmd_yaw = angles::normalize_angle(hit_yaw + lead_yaw);
          cmd_pitch = hit_pitch + lead_pitch;
        }
      }

      // 解析计算被跟装甲板的视线角速度，驱动末端速度自适应零滞后滤波并拦截甩枪掠过瞬态盲射
      const double plate_yaw =
        (target.armors_num > 0)
          ? (hit_target_yaw +
             static_cast<double>(idx) * (2.0 * M_PI / static_cast<double>(target.armors_num)))
          : hit_target_yaw;
      const double r_plate =
        (target.armors_num == 4 && (idx % 2 == 1)) ? target.radius_2 : target.radius_1;
      const double vax = v_target.x() + r_plate * std::sin(plate_yaw) * eff_v_yaw;
      const double vay = v_target.y() - r_plate * std::cos(plate_yaw) * eff_v_yaw;
      const double r_xy2 = std::max(0.10, hit_armor_position.head<2>().squaredNorm());
      const double los_yaw_vel =
        (hit_armor_position.x() * vay - hit_armor_position.y() * vax) / r_xy2;
      los_ang_speed = std::abs(los_yaw_vel);
      if (std::abs(gimbal_vel_yaw_ - los_yaw_vel) > 2.4) {
        fire_on_hit = false;
      }
      break;
    }
    case TRACKING_CENTER: {
      // 瞄准旋转圆柱正前方装甲板交汇面（车心向枪口方向前移平均旋转半径），保证俯仰弹道下坠与实际过中装甲板严丝合缝。
      const double center_xy = hit_center.head<2>().norm();
      const double r_front =
        (target.armors_num == 4 && target.radius_2 > 1e-3)
          ? 0.5 * (std::max(0.0, target.radius_1) + std::max(0.0, target.radius_2))
          : std::max(0.0, target.radius_1);
      Eigen::Vector3d center_aim_pos(hit_center.x(), hit_center.y(), hit_armor_position.z());
      if (r_front > 1e-3 && center_xy > r_front + min_xy_distance_) {
        const double front_scale = (center_xy - r_front) / center_xy;
        center_aim_pos.x() *= front_scale;
        center_aim_pos.y() *= front_scale;
      }
      if (
        !center_aim_pos.allFinite() || center_aim_pos.norm() < min_aim_distance_ ||
        center_aim_pos.head<2>().norm() < min_xy_distance_) {
        throw std::runtime_error("Invalid center target position");
      }

      double hit_yaw_raw = 0.0, hit_pitch_raw = 0.0;
      calcYawAndPitch(center_aim_pos, rpy_, hit_yaw_raw, hit_pitch_raw);
      const auto angle_offset =
        manual_compensator_->angleHardCorrect(center_aim_pos.head(2).norm(), center_aim_pos.z());
      const double pitch_offset = angle_offset[0] * M_PI / 180.0;
      const double yaw_offset = angle_offset[1] * M_PI / 180.0;
      const double hit_yaw = angles::normalize_angle(hit_yaw_raw + yaw_offset);
      const double hit_pitch = hit_pitch_raw + pitch_offset;
      gimbal_cmd.distance = center_aim_pos.norm();

      // 守株待兔相位火控：云台稳锁平移车心，仅在 t_hit 时刻某块预测装甲板正面转入枪口斜视有效命中窗时点射
      for (size_t i = 0; i < hit_armor_positions.size(); ++i) {
        const auto & ap = hit_armor_positions[i];
        if (
          !ap.allFinite() || ap.norm() < min_aim_distance_ ||
          ap.head<2>().norm() < min_xy_distance_) {
          continue;
        }
        double w_scale_i = 0.46;
        if (target.armors_num > 0) {
          const double sight_yaw_i = std::atan2(ap.y(), ap.x());
          const double plate_yaw_i =
            hit_target_yaw +
            static_cast<double>(i) * (2.0 * M_PI / static_cast<double>(target.armors_num));
          const double oblique_i =
            std::abs(angles::shortest_angular_distance(sight_yaw_i, plate_yaw_i));
          if (
            max_fire_armor_angle_deg_ > 0.0 && max_fire_armor_angle_deg_ < 180.0 &&
            oblique_i > (max_fire_armor_angle_deg_ * M_PI / 180.0)) {
            continue;
          }
          if (oblique_fire_shrink_) {
            w_scale_i *= std::clamp(std::cos(oblique_i), 0.35, 1.0);
          }
        }
        double plate_yaw_raw = 0.0, plate_pitch_raw = 0.0;
        calcYawAndPitch(ap, rpy_, plate_yaw_raw, plate_pitch_raw);
        const double plate_hit_yaw = angles::normalize_angle(plate_yaw_raw + yaw_offset);
        const double plate_hit_pitch = plate_pitch_raw + pitch_offset;
        // 中心锁相位点射不做 1.15x 退出滞回放宽，避免板尾离窗瞬间补出擦底盘尾弹
        if (isOnTarget(
              pred_gimbal_yaw, pred_gimbal_pitch, plate_hit_yaw, plate_hit_pitch, ap.norm(), false,
              w_scale_i)) {
          fire_on_hit = true;
          break;
        }
      }

      cmd_yaw = hit_yaw;
      cmd_pitch = hit_pitch;
      const double err_to_hit = std::abs(angles::shortest_angular_distance(rpy_[2], hit_yaw));
      const double slew_lead_scale = std::clamp(1.0 - (err_to_hit - 0.10) / 0.15, 0.0, 1.0);
      const double eff_ctrl_dt = ctrl_dt * slew_lead_scale;
      if (std::abs(eff_ctrl_dt) > 1e-6) {
        const Eigen::Vector3d cmd_center_pos = center_aim_pos + eff_ctrl_dt * v_target;
        if (
          cmd_center_pos.allFinite() && cmd_center_pos.norm() >= min_aim_distance_ &&
          cmd_center_pos.head<2>().norm() >= min_xy_distance_) {
          double raw_cmd_yaw = 0.0, raw_cmd_pitch = 0.0;
          calcYawAndPitch(cmd_center_pos, rpy_, raw_cmd_yaw, raw_cmd_pitch);
          const double lead_yaw = std::clamp(
            angles::shortest_angular_distance(hit_yaw, raw_cmd_yaw + yaw_offset), -max_lead_rad,
            max_lead_rad);
          const double lead_pitch =
            std::clamp((raw_cmd_pitch + pitch_offset) - hit_pitch, -max_lead_rad, max_lead_rad);
          cmd_yaw = angles::normalize_angle(hit_yaw + lead_yaw);
          cmd_pitch = hit_pitch + lead_pitch;
        }
      }

      const double r_xy2 = std::max(0.10, center_aim_pos.head<2>().squaredNorm());
      los_ang_speed =
        std::abs(center_aim_pos.x() * v_target.y() - center_aim_pos.y() * v_target.x()) / r_xy2;
      break;
    }
  }

  // 仅拦非有限值与 85° 垂直奇点，不对正常云台俯仰行程做窄限幅。
  if (
    !std::isfinite(cmd_yaw) || !std::isfinite(cmd_pitch) ||
    std::abs(cmd_pitch * 180.0 / M_PI) >= 85.0) {
    throw std::runtime_error("Gimbal aim angle out of physical singularity bounds");
  }
  // 单前向随动相机前半球门控：真实可见/短时外推目标绝不可能落在云台正后方(> max_aim_yaw_error_deg_)。
  const double max_aim_yaw_err_rad = max_aim_yaw_error_deg_ * M_PI / 180.0;
  if (std::abs(angles::shortest_angular_distance(rpy_[2], cmd_yaw)) > max_aim_yaw_err_rad) {
    throw std::runtime_error("Target aim yaw outside forward hemisphere");
  }

  gimbal_cmd.yaw = cmd_yaw * 180.0 / M_PI;
  gimbal_cmd.pitch = cmd_pitch * 180.0 / M_PI;

  bool cmd_clamped = false;
  // 绝对偏航角软限位：在进低通滤波之前先钳位目标，防止旋转靶车切板/外推把云台拖飞，
  // 同时避免超界后在边界盲打或滤波器跨 ±180° 反向回拉。
  if (yaw_limit_enabled_ && min_yaw_deg_ < max_yaw_deg_) {
    const double wrapped_yaw_deg = LowPassFilter::wrapDegrees(static_cast<float>(gimbal_cmd.yaw));
    const double clamped_yaw_deg = std::clamp(wrapped_yaw_deg, min_yaw_deg_, max_yaw_deg_);
    if (clamped_yaw_deg != wrapped_yaw_deg) {
      gimbal_cmd.yaw = clamped_yaw_deg;
      cmd_clamped = true;
    }
  }

  if (!has_last_cmd_) {
    // 重锁/恢复首帧以当前云台真实朝向 rpy_[2] 为锚点：前半球(±90°)内零延迟一步到位，超出部分限幅拦截。
    const float cur_yaw_deg =
      LowPassFilter::wrapDegrees(static_cast<float>(rpy_[2] * 180.0 / M_PI));
    const float acquire_delta =
      LowPassFilter::wrapDegrees(static_cast<float>(gimbal_cmd.yaw) - cur_yaw_deg);
    const float max_acq = static_cast<float>(max_acquire_yaw_step_deg_);
    if (std::abs(acquire_delta) > max_acq) {
      gimbal_cmd.yaw =
        LowPassFilter::wrapDegrees(cur_yaw_deg + std::clamp(acquire_delta, -max_acq, max_acq));
      cmd_clamped = true;
    }
  }

  double cmd_dt = LowPassFilter::kNominalDtSec;
  bool has_valid_dt = false;
  if (has_last_cmd_ && current_time.get_clock_type() == last_cmd_time_.get_clock_type()) {
    const double measured_dt = (current_time - last_cmd_time_).seconds();
    if (std::isfinite(measured_dt) && measured_dt > 1e-4 && measured_dt < 0.25) {
      cmd_dt = measured_dt;
      has_valid_dt = true;
    }
  }

  // 静止靶(<0.18 rad/s)保持完整平滑 alpha 杜绝微抖震荡；高速移动靶按视线角速度平滑提升至 max_alpha_ 消除斜坡拖尾。
  float step_alpha = alpha;
  if (dynamic_filter_enabled_ && std::isfinite(los_ang_speed) && max_alpha_ > alpha) {
    const double blend = std::clamp((los_ang_speed - 0.18) / 0.54, 0.0, 1.0);
    step_alpha = static_cast<float>(alpha + blend * (max_alpha_ - alpha));
  }
  low_pass_filter->update(
    static_cast<float>(gimbal_cmd.yaw), static_cast<float>(gimbal_cmd.pitch), cmd_dt, step_alpha);
  double filtered_yaw = low_pass_filter->getFilteredYaw();
  double filtered_pitch = low_pass_filter->getFilteredPitch();

  // 连续追踪单步角速度护栏：物理级拦截单帧大角度异常瞬跳甩头。
  if (has_valid_dt) {
    const double max_yaw_step = max_yaw_rate_deg_s_ * cmd_dt;
    const double max_pitch_step = max_pitch_rate_deg_s_ * cmd_dt;
    const double yaw_step =
      LowPassFilter::wrapDegrees(static_cast<float>(filtered_yaw - last_cmd_yaw_deg_));
    const double pitch_step = filtered_pitch - last_cmd_pitch_deg_;
    bool rate_clamped = false;
    if (std::abs(yaw_step) > max_yaw_step) {
      filtered_yaw = LowPassFilter::wrapDegrees(
        static_cast<float>(last_cmd_yaw_deg_ + std::clamp(yaw_step, -max_yaw_step, max_yaw_step)));
      rate_clamped = true;
    }
    if (std::abs(pitch_step) > max_pitch_step) {
      filtered_pitch =
        last_cmd_pitch_deg_ + std::clamp(pitch_step, -max_pitch_step, max_pitch_step);
      rate_clamped = true;
    }
    if (rate_clamped) {
      cmd_clamped = true;
      low_pass_filter->initialize(
        static_cast<float>(filtered_yaw), static_cast<float>(filtered_pitch));
    }
  }
  if (yaw_limit_enabled_ && min_yaw_deg_ < max_yaw_deg_) {
    const double wrapped_out = LowPassFilter::wrapDegrees(static_cast<float>(filtered_yaw));
    const double clamped_out = std::clamp(wrapped_out, min_yaw_deg_, max_yaw_deg_);
    if (clamped_out != wrapped_out) {
      filtered_yaw = clamped_out;
      cmd_clamped = true;
      low_pass_filter->initialize(
        static_cast<float>(filtered_yaw), static_cast<float>(filtered_pitch));
    }
  }
  has_last_cmd_ = true;
  last_cmd_yaw_deg_ = filtered_yaw;
  last_cmd_pitch_deg_ = filtered_pitch;
  last_cmd_time_ = current_time;

  // 开火判定严格基于解耦后的命中参考角 fire_on_hit，绝不受 controller_delay_ 超前量污染，并联动限幅抑制。
  const bool can_fire = fire_on_hit && !cmd_clamped;
  gimbal_cmd.fire_advice = can_fire;
  last_fire_advice_ = can_fire;

  gimbal_cmd.yaw = filtered_yaw;
  gimbal_cmd.pitch = filtered_pitch;
  const double filtered_yaw_rad = gimbal_cmd.yaw * M_PI / 180.0;
  const double filtered_pitch_rad = gimbal_cmd.pitch * M_PI / 180.0;
  gimbal_cmd.yaw_diff = angles::shortest_angular_distance(rpy_[2], filtered_yaw_rad) * 180.0 / M_PI;
  gimbal_cmd.pitch_diff = (filtered_pitch_rad - rpy_[1]) * 180.0 / M_PI;
  if (gimbal_cmd.fire_advice) {
    FYT_DEBUG("armor_solver", "You Need Fire!");
  }
  return gimbal_cmd;
}

bool Solver::isOnTarget(
  const double cur_yaw, const double cur_pitch, const double target_yaw, const double target_pitch,
  const double distance, const bool was_on_target, const double width_scale) const noexcept
{
  if (!std::isfinite(distance) || distance <= 0.0) {
    return false;
  }
  // Judge whether to shoot (strict 1.0x entry, smooth fire_hysteresis_scale_ hold)
  const double scale =
    (was_on_target && std::isfinite(fire_hysteresis_scale_) && fire_hysteresis_scale_ > 1.0)
      ? fire_hysteresis_scale_
      : 1.0;
  const double w_factor = std::isfinite(width_scale) ? std::clamp(width_scale, 0.25, 1.0) : 1.0;
  double shooting_range_yaw =
    std::abs(atan2((shooting_range_w_ * w_factor * scale) / 2.0, distance));
  double shooting_range_pitch = std::abs(atan2((shooting_range_h_ * scale) / 2.0, distance));
  // Limit the shooting area to 1 degree for TRACKING_ARMOR, and keep a tighter floor for narrow
  // TRACKING_CENTER phase windows so 3..5m spinning targets do not trigger early/late on chassis.
  const double base_min_deg = w_factor <= 0.60 ? 0.45 : 1.0;
  const double min_yaw_rad =
    (base_min_deg * scale * std::clamp(w_factor, 0.35, 1.0)) * M_PI / 180.0;
  const double min_pitch_rad = (1.0 * scale) * M_PI / 180.0;
  shooting_range_yaw = std::max(shooting_range_yaw, min_yaw_rad);
  shooting_range_pitch = std::max(shooting_range_pitch, min_pitch_rad);
  if (
    std::abs(angles::shortest_angular_distance(cur_yaw, target_yaw)) < shooting_range_yaw &&
    std::abs(cur_pitch - target_pitch) < shooting_range_pitch) {
    return true;
  }

  return false;
}

std::vector<Eigen::Vector3d> Solver::getArmorPositions(
  const Eigen::Vector3d & target_center, const double target_yaw, const double r1, const double r2,
  const double d_zc, const double d_za, const size_t armors_num) const noexcept
{
  auto armor_positions = std::vector<Eigen::Vector3d>(armors_num, Eigen::Vector3d::Zero());
  // Calculate the position of each armor
  bool is_current_pair = true;
  double r = 0., target_dz = 0.;
  for (size_t i = 0; i < armors_num; i++) {
    double temp_yaw = target_yaw + i * (2 * M_PI / armors_num);
    if (armors_num == 4) {
      r = is_current_pair ? r1 : r2;
      target_dz = d_zc + (is_current_pair ? 0 : d_za);
      is_current_pair = !is_current_pair;
    } else {
      r = r1;
      target_dz = d_zc;
    }
    armor_positions[i] =
      target_center + Eigen::Vector3d(-r * cos(temp_yaw), -r * sin(temp_yaw), target_dz);
  }
  return armor_positions;
}

int Solver::selectBestArmor(
  const std::vector<Eigen::Vector3d> & /*armor_positions*/, const Eigen::Vector3d & target_center,
  const double target_yaw, const double target_v_yaw, const size_t armors_num) const noexcept
{
  if (armors_num == 0) return 0;
  // Angle between the car's center and the X-axis
  double alpha = std::atan2(target_center.y(), target_center.x());
  // Angle between the front of observed armor and the X-axis
  double beta = target_yaw;

  // clang-format off
  Eigen::Matrix2d R_odom2center;
  Eigen::Matrix2d R_odom2armor;
  R_odom2center << std::cos(alpha), std::sin(alpha), 
                  -std::sin(alpha), std::cos(alpha);
  R_odom2armor << std::cos(beta), std::sin(beta), 
                 -std::sin(beta), std::cos(beta);
  // clang-format on
  Eigen::Matrix2d R_center2armor = R_odom2center.transpose() * R_odom2armor;

  // 使用全象限 atan2 替代 -asin，杜绝 |alpha - beta| > 90° 时镜像折返误选背面装甲板。
  const double decision_angle = std::atan2(-R_center2armor(0, 1), R_center2armor(0, 0));

  // Angle thresh of the armor jump
  double theta = (target_v_yaw > 0 ? side_angle_ : -side_angle_) / 180.0 * M_PI;

  // Avoid the frequent switch between two armor:
  // 非旋转目标且当前跟踪板位于前向可见扇区(<=68°)时严格锁定真实可见板 idx=0，
  // 彻底杜绝固定靶/平移靶 PnP 偏航角在 ±45° 边界微抖误切虚拟侧板引发云台左右往复摇晃。
  if (std::abs(target_v_yaw) < min_switching_v_yaw_) {
    if (std::abs(decision_angle) <= (68.0 * M_PI / 180.0)) {
      return 0;
    }
    theta = 0;
  }

  const double sector = 2.0 * M_PI / static_cast<double>(armors_num);
  double temp_angle =
    std::fmod(decision_angle + M_PI / static_cast<double>(armors_num) - theta, 2.0 * M_PI);
  if (temp_angle < 0.0) {
    temp_angle += 2.0 * M_PI;
  }

  int selected_id =
    static_cast<int>(std::floor(temp_angle / sector)) % static_cast<int>(armors_num);
  return selected_id;
}

double Solver::computeFlyingTimeFromMuzzle(const Eigen::Vector3d & p) const noexcept
{
  const double xy_dist = p.head<2>().norm();
  if (muzzle_offset_ > 1e-4 && xy_dist > muzzle_offset_ + 0.15) {
    const double approx_pitch = std::atan2(p.z(), xy_dist);
    const double d_air = std::max(0.10, xy_dist - muzzle_offset_ * std::cos(approx_pitch));
    const double z_air = p.z() - muzzle_offset_ * std::sin(approx_pitch);
    const double scale_xy = d_air / xy_dist;
    return trajectory_compensator_->getFlyingTime(
      Eigen::Vector3d(p.x() * scale_xy, p.y() * scale_xy, z_air));
  }
  return trajectory_compensator_->getFlyingTime(p);
}

void Solver::calcYawAndPitch(
  const Eigen::Vector3d & p, const std::array<double, 3> rpy, double & yaw,
  double & pitch) const noexcept
{
  (void)rpy;
  const double xy_dist = p.head<2>().norm();
  yaw = atan2(p.y(), p.x());
  pitch = atan2(p.z(), xy_dist);

  if (muzzle_offset_ > 1e-4 && xy_dist > muzzle_offset_ + 0.15) {
    double solve_pitch = pitch;
    for (int iter = 0; iter < 2; ++iter) {
      const double d_air = std::max(0.10, xy_dist - muzzle_offset_ * std::cos(solve_pitch));
      const double z_air = p.z() - muzzle_offset_ * std::sin(solve_pitch);
      const double scale_xy = d_air / xy_dist;
      const Eigen::Vector3d p_air(p.x() * scale_xy, p.y() * scale_xy, z_air);
      double temp_pitch = std::atan2(z_air, d_air);
      if (!trajectory_compensator_->compensate(p_air, temp_pitch)) {
        return;
      }
      solve_pitch = temp_pitch;
    }
    pitch = solve_pitch;
    return;
  }

  if (double temp_pitch = pitch; trajectory_compensator_->compensate(p, temp_pitch)) {
    pitch = temp_pitch;
  }
}

std::vector<std::pair<double, double>> Solver::getTrajectory() const noexcept
{
  auto trajectory = trajectory_compensator_->getTrajectory(15, rpy_[1]);
  // Rotate
  for (auto & p : trajectory) {
    double x = p.first;
    double y = p.second;
    p.first = x * cos(rpy_[1]) + y * sin(rpy_[1]);
    p.second = -x * sin(rpy_[1]) + y * cos(rpy_[1]);
  }
  return trajectory;
}
void Solver::set_interrupted()
{
  low_pass_filter->setInterrupted(1);
  has_last_cmd_ = false;
  last_fire_advice_ = false;
  has_effective_shoot_delay_ = false;
  has_last_gimbal_sample_ = false;
  gimbal_vel_yaw_ = 0.0;
  gimbal_vel_pitch_ = 0.0;
}

}  // namespace fyt::auto_aim
