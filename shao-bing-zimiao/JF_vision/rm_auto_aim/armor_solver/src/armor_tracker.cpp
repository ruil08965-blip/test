// Copyright Chen Jun 2023. Licensed under the MIT License.
//
// Additional modifications and features by Chengfu Zou, Labor. Licensed under Apache License 2.0.
//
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

#include "armor_solver/armor_tracker.hpp"
// std
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <memory>
#include <string>
// ros2
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/convert.h>

#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
// third party
#include <angles/angles.h>
// project
#include "rm_utils/logger/log.hpp"

namespace fyt::auto_aim
{
namespace
{
using Diagnostic = rm_interfaces::msg::TrackerDiagnostics;
double stampSeconds(const std_msgs::msg::Header & header)
{
  return static_cast<double>(header.stamp.sec) + header.stamp.nanosec * 1e-9;
}
bool finiteArmor(const Tracker::Armor & armor)
{
  const auto & p = armor.pose.position;
  const auto & q = armor.pose.orientation;
  const double norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  return !armor.number.empty() && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
         std::isfinite(norm) && norm > 1e-12;
}
double rawArmorYaw(const Tracker::Armor & armor) noexcept
{
  const auto & q = armor.pose.orientation;
  const double norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (!std::isfinite(norm) || norm <= 1e-12) return 0.0;
  const tf2::Quaternion value(q.x / norm, q.y / norm, q.z / norm, q.w / norm);
  const tf2::Matrix3x3 rot(value);
  // 与上游 pose_continuity 统一：用装甲板 +X 法向轴 R.col(0) 的水平投影提 yaw，
  // 杜绝大俯仰伴随横滚时 ZYX 欧拉角 getRPY 发生 ±180° 等价跳变。
  double nx = rot[0][0];
  double ny = rot[1][0];
  const double n_xy = std::hypot(nx, ny);
  const double px = armor.pose.position.x;
  const double py = armor.pose.position.y;
  const double p_xy = std::hypot(px, py);
  if (n_xy < 1e-4) {
    return p_xy > 1e-4 ? std::atan2(py, px) : 0.0;
  }
  // 物理朝向保护：可见前向装甲板 +X 内法向（指向敌车中心）必须背离原点；
  // 若极端姿态畸变导致法向朝向原点一侧，自动翻回正向，防止把车中心反推到自身云台或背后。
  if (p_xy > 0.1 && (nx * px + ny * py) < 0.0) {
    nx = -nx;
    ny = -ny;
  }
  return std::atan2(ny, nx);
}
double yawNear(const Tracker::Armor & armor, double reference) noexcept
{
  return reference + angles::shortest_angular_distance(reference, rawArmorYaw(armor));
}
}  // namespace

Tracker::Tracker(double max_match_distance, double max_match_yaw_diff)
: tracker_state(LOST),
  tracked_id(""),
  tracked_armors_num(ArmorsNum::NORMAL_4),
  measurement(Eigen::VectorXd::Zero(Z_N)),
  target_state(Eigen::VectorXd::Zero(X_N)),
  d_za(0),
  another_r(0.26),
  d_zc(0),
  max_match_distance_(max_match_distance),
  max_match_yaw_diff_(max_match_yaw_diff),
  detect_count_(0),
  last_yaw_(0)
{
}

void Tracker::initImmFilters(
  const RobotStateEKF::UpdateQFunc & spin_u_q, const RobotStateEKF::UpdateRFunc & spin_u_r,
  const RobotStateEKF::MatrixXX & spin_p0, const PlateStateKF::UpdateQFunc & plate_u_q,
  const PlateStateKF::UpdateRFunc & plate_u_r, const PlateStateKF::MatrixXX & plate_p0) noexcept
{
  plate_kf_ = std::make_unique<PlateStateKF>(
    PlatePredict{0.005}, PlateMeasure{}, plate_u_q, plate_u_r, plate_p0);
  for (auto & h : spin_hypos_) {
    h.ekf = std::make_unique<RobotStateEKF>(Predict{0.005}, Measure{}, spin_u_q, spin_u_r, spin_p0);
    h.state = Eigen::VectorXd::Zero(X_N);
    h.another_r = 0.26;
    h.d_za = 0.0;
    h.d_zc = 0.0;
  }
}

void Tracker::reset() noexcept
{
  tracker_state = LOST;
  tracked_id.clear();
  tracked_armors_num = ArmorsNum::NORMAL_4;
  tracked_armor = Armor{};
  target_state = Eigen::VectorXd::Zero(X_N);
  measurement = Eigen::VectorXd::Zero(Z_N);
  detect_count_ = 0;
  high_nis_streak_ = 0;
  maneuver_suppress_left_ = 0;
  last_update_stamp_ = last_match_stamp_ = -1;
  last_yaw_ = 0;
  d_za = d_zc = 0;
  another_r = 0.26;
  dt_ = 0.005;
  if (ekf) ekf->reset(target_state);

  plate_state_.setZero();
  if (plate_kf_) plate_kf_->reset(plate_state_);
  for (auto & h : spin_hypos_) {
    h.state = Eigen::VectorXd::Zero(X_N);
    h.another_r = 0.26;
    h.d_za = 0.0;
    h.d_zc = 0.0;
    if (h.ekf) h.ekf->reset(h.state);
  }
  spin_active_ = false;
  active_spin_idx_ = 0;
  confirmed_spin_sign_ = 0.0;
  last_jump_stamp_ = -1.0;
  last_matched_theta_abs_ = 0.0;
  last_matched_plate_pos_.setZero();
  has_matched_plate_pos_ = false;
}

void Tracker::init(const Armors::SharedPtr & armors_msg) noexcept
{
  reset();
  diagnostic = Diagnostic{};
  diagnostic.header = armors_msg->header;
  diagnostic.position_residual = diagnostic.yaw_residual = -1;
  diagnostic.nis = -1;
  const double stamp = stampSeconds(armors_msg->header);
  if (!std::isfinite(stamp) || stamp <= 0) {
    diagnostic.reason = Diagnostic::INVALID_TIME;
    return;
  }
  const Armor * best = nullptr;
  for (const auto & armor : armors_msg->armors) {
    if (!finiteArmor(armor)) continue;
    if (!best || armor.distance_to_image_center < best->distance_to_image_center) best = &armor;
  }
  if (!best) {
    diagnostic.reason = Diagnostic::NO_INPUT;
    return;
  }
  tracked_armor = *best;
  tracked_id = tracked_armor.number;
  tracked_armors_num = tracked_id == "outpost" ? ArmorsNum::OUTPOST_3 : ArmorsNum::NORMAL_4;
  const bool use_imm = imm_enabled && plate_kf_ && spin_hypos_[0].ekf && spin_hypos_[1].ekf;
  if (use_imm) {
    initImmState(tracked_armor, stamp);
  } else {
    initEKF(tracked_armor);
  }
  tracker_state = DETECTING;
  last_update_stamp_ = last_match_stamp_ = stamp;
  diagnostic.reason = Diagnostic::INITIALIZING;
  diagnostic.state = tracker_state;
}

void Tracker::initImmState(const Armor & a, double /*stamp*/) noexcept
{
  const double xa = a.pose.position.x;
  const double ya = a.pose.position.y;
  const double za = a.pose.position.z;
  const double raw_yaw = rawArmorYaw(a);
  const double alpha = (std::hypot(xa, ya) > 1e-4) ? std::atan2(ya, xa) : raw_yaw;
  const double theta_abs = std::abs(angles::shortest_angular_distance(alpha, raw_yaw));

  // 模态 A：6 维三维板面直跟 KF (r = 0, v_yaw = 0)，与 PnP 偏航角零耦合
  plate_state_ << xa, 0.0, ya, 0.0, za, 0.0;
  plate_kf_->reset(plate_state_);

  // 模态 B：H_minus (alpha - theta_abs) 与 H_plus (alpha + theta_abs) 双对称分支并行初始化
  const double r0 = 0.26;
  const std::array<double, 2> init_yaws = {alpha - theta_abs, alpha + theta_abs};
  for (int i = 0; i < 2; ++i) {
    auto & h = spin_hypos_[i];
    const double psi = init_yaws[i];
    const double xc = xa + r0 * std::cos(psi);
    const double yc = ya + r0 * std::sin(psi);
    h.state = Eigen::VectorXd::Zero(X_N);
    h.state << xc, 0.0, yc, 0.0, za, 0.0, psi, 0.0, r0, 0.0;
    h.another_r = r0;
    h.d_za = 0.0;
    h.d_zc = 0.0;
    h.ekf->reset(h.state);
  }

  spin_active_ = false;
  active_spin_idx_ = 0;
  confirmed_spin_sign_ = 0.0;
  last_jump_stamp_ = -1.0;
  last_matched_theta_abs_ = theta_abs;
  last_matched_plate_pos_ = Eigen::Vector3d(xa, ya, za);
  has_matched_plate_pos_ = true;
  last_yaw_ = raw_yaw;
  measurement = Eigen::Vector4d(xa, ya, za, raw_yaw);
  exportPlateStateToTarget(raw_yaw);
  if (ekf) ekf->reset(target_state);
}

void Tracker::clampSpinHypothesis(SpinHypothesis & h) const noexcept
{
  bool clamped = false;
  auto clampVal = [&](int index, double lower, double upper) {
    if (h.state(index) < lower || h.state(index) > upper) {
      h.state(index) = std::clamp(h.state(index), lower, upper);
      clamped = true;
    }
  };
  clampVal(1, -max_linear_velocity, max_linear_velocity);
  clampVal(3, -max_linear_velocity, max_linear_velocity);
  clampVal(5, -max_z_velocity, max_z_velocity);
  const bool keep_spin_floor =
    spin_active_ && (last_jump_stamp_ <= 0.0 || (last_update_stamp_ - last_jump_stamp_) < 0.75);
  const double min_spin_w = keep_spin_floor ? 0.80 : 0.0;
  if (spin_active_ && confirmed_spin_sign_ > 0.0) {
    clampVal(7, min_spin_w, max_angular_velocity);
  } else if (spin_active_ && confirmed_spin_sign_ < 0.0) {
    clampVal(7, -max_angular_velocity, -min_spin_w);
  } else {
    clampVal(7, -max_angular_velocity, max_angular_velocity);
  }
  const double r_old = h.state(8);
  const double r_clamped = std::clamp(r_old, 0.18, 0.34);
  if (r_clamped != r_old) {
    const double dr = r_clamped - r_old;
    h.state(0) += dr * std::cos(h.state(6));
    h.state(2) += dr * std::sin(h.state(6));
    h.state(8) = r_clamped;
    clamped = true;
  }
  h.another_r = std::clamp(h.another_r, 0.18, 0.34);
  if (clamped && h.ekf) {
    h.ekf->setState(h.state);
  }
}

void Tracker::exportPlateStateToTarget(double plate_yaw) noexcept
{
  bool plate_clamped = false;
  auto clampPlate = [&](int idx, double lo, double hi) {
    if (plate_state_(idx) < lo || plate_state_(idx) > hi) {
      plate_state_(idx) = std::clamp(plate_state_(idx), lo, hi);
      plate_clamped = true;
    }
  };
  clampPlate(1, -max_linear_velocity, max_linear_velocity);
  clampPlate(3, -max_linear_velocity, max_linear_velocity);
  clampPlate(5, -max_z_velocity, max_z_velocity);
  if (plate_clamped && plate_kf_) {
    plate_kf_->setState(plate_state_);
  }

  target_state = Eigen::VectorXd::Zero(X_N);
  target_state(0) = plate_state_(0);
  target_state(1) = plate_state_(1);
  target_state(2) = plate_state_(2);
  target_state(3) = plate_state_(3);
  target_state(4) = plate_state_(4);
  target_state(5) = plate_state_(5);
  target_state(6) = plate_yaw;
  target_state(7) = 0.0;
  target_state(8) = 0.0;
  target_state(9) = 0.0;
  another_r = 0.0;
  d_za = 0.0;
  d_zc = 0.0;
}

void Tracker::exportSpinHypothesisToTarget(const SpinHypothesis & h) noexcept
{
  target_state = h.state;
  another_r = h.another_r;
  d_za = h.d_za;
  d_zc = h.d_zc;
}

void Tracker::updateImm(
  const Armors::SharedPtr & armors_msg, double stamp, double elapsed, double age) noexcept
{
  dt_ = elapsed;
  diagnostic.dt = dt_;
  diagnostic.since_last_match = age;

  plate_kf_->setPredictFunc(PlatePredict{dt_});
  plate_state_ = plate_kf_->predict();

  const auto spin_model =
    tracked_id == "outpost" ? MotionModel::CONSTANT_ROTATION : MotionModel::CONSTANT_VEL_ROT;
  for (auto & h : spin_hypos_) {
    h.ekf->setPredictFunc(Predict{dt_, spin_model});
    h.state = h.ekf->predict();
  }

  const Eigen::Vector3d plate_pred_pos(plate_state_(0), plate_state_(2), plate_state_(4));
  const Eigen::Vector3d ref_pos =
    spin_active_ ? getArmorPositionFromState(spin_hypos_[active_spin_idx_].state) : plate_pred_pos;

  const Armor * selected = nullptr;
  double min_position_diff = DBL_MAX;
  int same_id_count = 0;
  for (const auto & armor : armors_msg->armors) {
    if (armor.number != tracked_id || !finiteArmor(armor)) continue;
    ++same_id_count;
    const auto & p = armor.pose.position;
    const double error = (ref_pos - Eigen::Vector3d(p.x, p.y, p.z)).norm();
    if (error < min_position_diff) {
      selected = &armor;
      min_position_diff = error;
    }
  }

  diagnostic.reason = armors_msg->armors.empty() ? Diagnostic::NO_INPUT : Diagnostic::NO_SAME_ID;
  bool matched = false;
  bool jumped = false;

  auto selectDisambiguatedYaw = [this](
                                  const SpinHypothesis & h, double px, double py, double raw_yaw,
                                  double dir_sign) {
    const double alpha = (std::hypot(px, py) > 1e-4) ? std::atan2(py, px) : raw_yaw;
    const double theta_abs = std::abs(angles::shortest_angular_distance(alpha, raw_yaw));
    const double psi_pred = h.state(6);
    const double psi_last = psi_pred - h.state(7) * dt_;
    const double psi_m = psi_pred + angles::shortest_angular_distance(psi_pred, alpha - theta_abs);
    const double psi_p = psi_pred + angles::shortest_angular_distance(psi_pred, alpha + theta_abs);
    const double r_est = std::clamp(h.state(8), 0.18, 0.34);
    const Eigen::Vector2d c_pred(h.state(0), h.state(2));
    const Eigen::Vector2d c_m(px + r_est * std::cos(psi_m), py + r_est * std::sin(psi_m));
    const Eigen::Vector2d c_p(px + r_est * std::cos(psi_p), py + r_est * std::sin(psi_p));
    double cost_m = (c_m - c_pred).squaredNorm() / (0.045 * 0.045) +
                    std::pow(psi_m - psi_pred, 2) / (0.28 * 0.28);
    double cost_p = (c_p - c_pred).squaredNorm() / (0.045 * 0.045) +
                    std::pow(psi_p - psi_pred, 2) / (0.28 * 0.28);
    if (dir_sign != 0.0) {
      const double back_m = -dir_sign * (psi_m - psi_last) - 0.02;
      const double back_p = -dir_sign * (psi_p - psi_last) - 0.02;
      if (back_m > 0.0) cost_m += std::pow(back_m / 0.025, 2);
      if (back_p > 0.0) cost_p += std::pow(back_p / 0.025, 2);
    }
    return (cost_m <= cost_p) ? psi_m : psi_p;
  };

  if (selected) {
    const auto & p = selected->pose.position;
    const double raw_yaw = rawArmorYaw(*selected);
    const double alpha_cur = (std::hypot(p.x, p.y) > 1e-4) ? std::atan2(p.y, p.x) : raw_yaw;
    const double theta_abs_cur = std::abs(angles::shortest_angular_distance(alpha_cur, raw_yaw));
    const Eigen::Vector3d cur_pos(p.x, p.y, p.z);
    const double plate_pred_diff = (cur_pos - plate_pred_pos).norm();

    double pos_from_last_xy = 0.0;
    double dz_from_last = 0.0;
    double d_perp = 0.0;
    if (has_matched_plate_pos_) {
      const double dx = p.x - last_matched_plate_pos_.x();
      const double dy = p.y - last_matched_plate_pos_.y();
      pos_from_last_xy = std::hypot(dx, dy);
      dz_from_last = std::abs(p.z - last_matched_plate_pos_.z());
      const double mid_x = 0.5 * (last_matched_plate_pos_.x() + p.x);
      const double mid_y = 0.5 * (last_matched_plate_pos_.y() + p.y);
      const double alpha_mid =
        (std::hypot(mid_x, mid_y) > 1e-4) ? std::atan2(mid_y, mid_x) : raw_yaw;
      d_perp = -std::sin(alpha_mid) * dx + std::cos(alpha_mid) * dy;
    }

    const double jump_xy_max = std::max(max_match_distance_, 0.58);
    const double jump_age = std::max(age, 0.004);
    const double jump_perp_speed = std::abs(d_perp) / jump_age;
    // 相邻两块装甲板物理夹角为 90°(或前哨站 120°)，真实换板前后两板视线斜角之和必接近 90°(>=47°)，
    // 从几何根源上杜绝单块正视固定靶/平移靶在自车小陀螺或折返抖动时误判为换板。
    const bool multi_plate_angle_sum = (last_matched_theta_abs_ + theta_abs_cur) >= 0.52;
    const bool backward_overlap_ghost = spin_active_ && (d_perp * confirmed_spin_sign_ < 0.0) &&
                                        last_jump_stamp_ > 0.0 && (stamp - last_jump_stamp_) < 0.45;
    bool confirmed_spin_next_plate = false;
    if (spin_active_ && has_matched_plate_pos_ && confirmed_spin_sign_ != 0.0) {
      const auto & ha = spin_hypos_[active_spin_idx_];
      const double step_yaw_pred =
        -confirmed_spin_sign_ * (2.0 * M_PI / static_cast<double>(tracked_armors_num));
      const double pred_next_yaw = ha.state(6) + step_yaw_pred;
      const double r_next =
        (tracked_armors_num == ArmorsNum::NORMAL_4) ? ha.another_r : ha.state(8);
      const Eigen::Vector2d pred_next_xy(
        ha.state(0) - r_next * std::cos(pred_next_yaw),
        ha.state(2) - r_next * std::sin(pred_next_yaw));
      const double next_err = (pred_next_xy - Eigen::Vector2d(p.x, p.y)).norm();
      confirmed_spin_next_plate =
        !backward_overlap_ghost && dz_from_last < 0.20 && (d_perp * confirmed_spin_sign_) >= 0.12 &&
        min_position_diff >= 0.15 && next_err < std::min(0.28, min_position_diff * 0.85);
    }
    const bool is_spatial_jump =
      confirmed_spin_next_plate ||
      (!backward_overlap_ghost && has_matched_plate_pos_ && multi_plate_angle_sum &&
       dz_from_last < 0.20 && age <= 0.085 && pos_from_last_xy >= 0.19 &&
       pos_from_last_xy <= jump_xy_max && std::abs(d_perp) >= 0.15 && jump_perp_speed >= 3.6 &&
       ((!spin_active_ && plate_pred_diff >= 0.15) || (spin_active_ && min_position_diff >= 0.15)));

    if (backward_overlap_ghost && min_position_diff >= 0.15) {
      // 双板 ±45° 交叠区刚向前切入新板后，旧退场板偶发回闪 1 帧：直接忽略旧板残影，保持新板角速度与车心不回跳
      high_nis_streak_ = 0;
      diagnostic.position_residual = min_position_diff;
      diagnostic.reason = Diagnostic::POSITION_GATE;
    } else if (is_spatial_jump) {
      // 三维空间换板跳变确认旋转：由三维切向弦位移符号唯一判定物理旋向 (+1=CCW, -1=CW)
      const double spin_sign = (d_perp > 0.0) ? 1.0 : -1.0;
      const double alpha_new = (std::hypot(p.x, p.y) > 1e-4) ? std::atan2(p.y, p.x) : raw_yaw;
      const double theta_abs_new = std::abs(angles::shortest_angular_distance(alpha_new, raw_yaw));
      const double psi_enter_meas = alpha_new - spin_sign * theta_abs_new;
      const double step_yaw = -spin_sign * (2.0 * M_PI / static_cast<double>(tracked_armors_num));

      std::array<double, 2> hypo_costs = {0.0, 0.0};
      for (int i = 0; i < 2; ++i) {
        const auto & xh = spin_hypos_[i].state;
        const double pred_new_yaw = xh(6) + step_yaw;
        const double r_new =
          (tracked_armors_num == ArmorsNum::NORMAL_4) ? spin_hypos_[i].another_r : xh(8);
        const Eigen::Vector2d pred_new_xy(
          xh(0) - r_new * std::cos(pred_new_yaw), xh(2) - r_new * std::sin(pred_new_yaw));
        const double pos_err2 = (pred_new_xy - Eigen::Vector2d(p.x, p.y)).squaredNorm();
        const double yaw_err = angles::shortest_angular_distance(pred_new_yaw, psi_enter_meas);
        const double wrong_omega = std::max(0.0, -spin_sign * xh(7));
        hypo_costs[i] =
          pos_err2 / (0.08 * 0.08) + (yaw_err * yaw_err) / (0.35 * 0.35) + wrong_omega * 4.0;
      }

      const int w = (spin_active_ && confirmed_spin_sign_ * spin_sign > 0.0)
                      ? active_spin_idx_
                      : ((hypo_costs[0] <= hypo_costs[1]) ? 0 : 1);
      auto & hw = spin_hypos_[w];
      const bool first_or_reversed_spin =
        (!spin_active_) || (confirmed_spin_sign_ * spin_sign < 0.0);

      const double stepped_ref = hw.state(6) + step_yaw;
      const double new_yaw =
        stepped_ref + angles::shortest_angular_distance(stepped_ref, psi_enter_meas);
      hw.state(6) = new_yaw;
      if (tracked_armors_num == ArmorsNum::NORMAL_4) {
        hw.d_za = hw.state(4) + hw.state(9) - p.z;
        std::swap(hw.state(8), hw.another_r);
        hw.d_zc = (hw.d_zc == 0.0) ? -hw.d_za : 0.0;
        hw.state(9) = hw.d_zc;
      }

      const Eigen::Vector3d infer_p = getArmorPositionFromState(hw.state);
      bool center_reset = false;
      if ((cur_pos - infer_p).norm() > std::min(max_match_distance_, 0.22)) {
        hw.d_zc = 0.0;
        const double r_cur = std::clamp(hw.state(8), 0.18, 0.34);
        hw.state(8) = r_cur;
        hw.state(0) = p.x + r_cur * std::cos(new_yaw);
        hw.state(1) *= 0.25;
        hw.state(2) = p.y + r_cur * std::sin(new_yaw);
        hw.state(3) *= 0.25;
        hw.state(4) = p.z;
        hw.state(5) = 0.0;
        hw.state(9) = 0.0;
        center_reset = true;
      }
      if (first_or_reversed_spin && spin_sign * hw.state(7) < 1.5) {
        hw.state(7) = spin_sign * 2.0;
      } else if (!first_or_reversed_spin && last_jump_stamp_ > 0.0) {
        const double dt_jump = stamp - last_jump_stamp_;
        if (dt_jump > 0.08 && dt_jump < 1.20) {
          const double omega_sector = std::clamp(
            spin_sign * (2.0 * M_PI / static_cast<double>(tracked_armors_num)) / dt_jump,
            -max_angular_velocity, max_angular_velocity);
          if (spin_sign * hw.state(7) < 0.75 * std::abs(omega_sector)) {
            hw.state(7) = 0.35 * hw.state(7) + 0.65 * omega_sector;
            hw.ekf->resetStateVariance(7, 1.5);
          } else if (std::abs(hw.state(7) - omega_sector) > 0.15 * std::abs(omega_sector)) {
            hw.state(7) = 0.75 * hw.state(7) + 0.25 * omega_sector;
          }
        }
      }

      hw.ekf->setState(hw.state);
      hw.ekf->resetStateVariance(6, 0.04);
      if (first_or_reversed_spin) {
        hw.ekf->resetStateVariance(7, 3.0);
      }
      if (center_reset) {
        for (const int pos_i : {0, 2, 4}) hw.ekf->resetStateVariance(pos_i, 2.0e-3);
        for (const int vel_i : {1, 3}) hw.ekf->resetStateVariance(vel_i, 0.08);
        hw.ekf->resetStateVariance(5, 0.02);
        hw.ekf->resetStateVariance(9, 1.0e-3);
      }

      spin_active_ = true;
      active_spin_idx_ = w;
      confirmed_spin_sign_ = spin_sign;
      last_jump_stamp_ = stamp;

      const Eigen::Vector4d z4(p.x, p.y, p.z, new_yaw);
      hw.state = hw.ekf->update(z4);
      clampSpinHypothesis(hw);

      // 将另一分支同步至已确认的唯一真实旋转状态
      auto & h_other = spin_hypos_[1 - w];
      h_other.state = hw.state;
      h_other.another_r = hw.another_r;
      h_other.d_za = hw.d_za;
      h_other.d_zc = hw.d_zc;
      h_other.ekf->setStateAndCovariance(hw.state, hw.ekf->covariance());

      // 同步重锚定三维板面滤波器至新板
      plate_state_ << p.x, hw.state(1), p.y, hw.state(3), p.z, 0.0;
      plate_kf_->setState(plate_state_);
      for (const int pos_i : {0, 2, 4}) plate_kf_->resetStateVariance(pos_i, 1.5e-3);
      for (const int vel_i : {1, 3}) plate_kf_->resetStateVariance(vel_i, 0.08);

      tracked_armor = *selected;
      last_yaw_ = new_yaw;
      last_matched_theta_abs_ = theta_abs_new;
      last_matched_plate_pos_ = cur_pos;
      has_matched_plate_pos_ = true;
      measurement = z4;
      diagnostic.position_residual = min_position_diff;
      diagnostic.yaw_residual = std::abs(angles::shortest_angular_distance(stepped_ref, new_yaw));
      diagnostic.reason = Diagnostic::ARMOR_JUMP;
      jumped = true;
      high_nis_streak_ = 0;
    } else if (!spin_active_) {
      // 模态 A 同板匹配：6 维三维板面直跟 (不受 PnP 偏航镜像跳变影响) + 后台推进双对称旋转假设
      const double cont_yaw = last_yaw_ + angles::shortest_angular_distance(last_yaw_, raw_yaw);
      diagnostic.position_residual = min_position_diff;
      diagnostic.yaw_residual = std::abs(cont_yaw - last_yaw_);
      if (min_position_diff < max_match_distance_) {
        const Eigen::Vector3d z3(p.x, p.y, p.z);
        if (nis_gate_enabled) {
          const auto gated = plate_kf_->updateGated(z3, 0.80 * nis_threshold);
          diagnostic.nis = gated.nis;
          if (gated.accepted) {
            plate_state_ = gated.state;
            matched = true;
            high_nis_streak_ = 0;
            if (maneuver_suppress_left_ > 0) --maneuver_suppress_left_;
            diagnostic.reason = Diagnostic::MATCHED;
          } else {
            ++high_nis_streak_;
            if (
              adaptive_nis_maneuver && maneuver_nis_streak_thres >= 2 &&
              high_nis_streak_ >= maneuver_nis_streak_thres && min_position_diff <= 0.35) {
              plate_state_(0) = p.x;
              plate_state_(1) *= 0.15;
              plate_state_(2) = p.y;
              plate_state_(3) *= 0.15;
              plate_state_(4) = p.z;
              plate_state_(5) = 0.0;
              plate_kf_->setState(plate_state_);
              for (const int pos_i : {0, 2, 4}) plate_kf_->resetStateVariance(pos_i, 1.5e-3);
              const double vel_var =
                std::clamp(0.01 * std::max(2.0, maneuver_vel_cov_scale), 0.04, 0.25);
              for (const int vel_i : {1, 3}) plate_kf_->resetStateVariance(vel_i, vel_var);
              plate_kf_->resetStateVariance(5, 0.02);

              const double alpha = (std::hypot(p.x, p.y) > 1e-4) ? std::atan2(p.y, p.x) : raw_yaw;
              const double theta_abs = std::abs(angles::shortest_angular_distance(alpha, raw_yaw));
              const std::array<double, 2> turn_yaws = {alpha - theta_abs, alpha + theta_abs};
              for (int i = 0; i < 2; ++i) {
                auto & h = spin_hypos_[i];
                const double r_cur = std::clamp(h.state(8), 0.18, 0.34);
                const double psi =
                  h.state(6) + angles::shortest_angular_distance(h.state(6), turn_yaws[i]);
                h.state(0) = p.x + r_cur * std::cos(psi);
                h.state(1) *= 0.15;
                h.state(2) = p.y + r_cur * std::sin(psi);
                h.state(3) *= 0.15;
                h.state(4) = p.z - h.state(9);
                h.state(5) = 0.0;
                h.state(6) = psi;
                h.ekf->setState(h.state);
                for (const int pos_i : {0, 2, 4}) h.ekf->resetStateVariance(pos_i, 2.0e-3);
                for (const int vel_i : {1, 3}) h.ekf->resetStateVariance(vel_i, vel_var);
              }
              matched = true;
              high_nis_streak_ = 0;
              maneuver_suppress_left_ = std::max(0, maneuver_fire_suppress_frames);
              diagnostic.reason = Diagnostic::MATCHED;
            } else {
              diagnostic.reason = Diagnostic::INNOVATION_GATE;
            }
          }
        } else {
          plate_state_ = plate_kf_->update(z3);
          matched = true;
          high_nis_streak_ = 0;
          if (maneuver_suppress_left_ > 0) --maneuver_suppress_left_;
          diagnostic.reason = Diagnostic::MATCHED;
        }

        if (matched) {
          for (auto & h : spin_hypos_) {
            const double hypo_dir =
              (std::abs(h.state(7)) > 1.2) ? std::copysign(1.0, h.state(7)) : 0.0;
            const double psi_sel = selectDisambiguatedYaw(h, p.x, p.y, raw_yaw, hypo_dir);
            if (std::abs(psi_sel - h.state(6)) < max_match_yaw_diff_) {
              h.state = h.ekf->update(Eigen::Vector4d(p.x, p.y, p.z, psi_sel));
              clampSpinHypothesis(h);
            }
          }
          tracked_armor = *selected;
          last_yaw_ = cont_yaw;
          last_matched_theta_abs_ = theta_abs_cur;
          last_matched_plate_pos_ = cur_pos;
          has_matched_plate_pos_ = true;
          measurement = Eigen::Vector4d(p.x, p.y, p.z, raw_yaw);
        }
      } else {
        high_nis_streak_ = 0;
        diagnostic.reason = Diagnostic::POSITION_GATE;
      }
    } else {
      // 模态 B 同板匹配：在已确认旋转分支上融合双候选消歧观测
      auto & ha = spin_hypos_[active_spin_idx_];
      const double psi_sel = selectDisambiguatedYaw(ha, p.x, p.y, raw_yaw, confirmed_spin_sign_);
      const double yaw_diff = std::abs(psi_sel - ha.state(6));
      diagnostic.position_residual = min_position_diff;
      diagnostic.yaw_residual = yaw_diff;
      if (min_position_diff < max_match_distance_ && yaw_diff < max_match_yaw_diff_) {
        const Eigen::Vector4d z4(p.x, p.y, p.z, psi_sel);
        if (nis_gate_enabled) {
          const auto gated = ha.ekf->updateGated(z4, nis_threshold);
          diagnostic.nis = gated.nis;
          if (gated.accepted) {
            ha.state = gated.state;
            matched = true;
            high_nis_streak_ = 0;
            if (maneuver_suppress_left_ > 0) --maneuver_suppress_left_;
            diagnostic.reason = Diagnostic::MATCHED;
          } else {
            ++high_nis_streak_;
            if (
              adaptive_nis_maneuver && maneuver_nis_streak_thres >= 2 &&
              high_nis_streak_ >= maneuver_nis_streak_thres && min_position_diff <= 0.32 &&
              yaw_diff <= 0.50) {
              const double r_cur = std::clamp(ha.state(8), 0.18, 0.34);
              ha.state(0) = p.x + r_cur * std::cos(psi_sel);
              ha.state(1) *= 0.15;
              ha.state(2) = p.y + r_cur * std::sin(psi_sel);
              ha.state(3) *= 0.15;
              ha.state(4) = p.z - ha.state(9);
              ha.state(5) = 0.0;
              ha.state(6) = psi_sel;
              ha.ekf->setState(ha.state);
              for (const int pos_i : {0, 2, 4}) ha.ekf->resetStateVariance(pos_i, 1.5e-3);
              const double vel_var =
                std::clamp(0.01 * std::max(2.0, maneuver_vel_cov_scale), 0.04, 0.25);
              for (const int vel_i : {1, 3}) ha.ekf->resetStateVariance(vel_i, vel_var);
              ha.ekf->resetStateVariance(5, 0.02);
              matched = true;
              high_nis_streak_ = 0;
              maneuver_suppress_left_ = std::max(0, maneuver_fire_suppress_frames);
              diagnostic.reason = Diagnostic::MATCHED;
            } else {
              diagnostic.reason = Diagnostic::INNOVATION_GATE;
            }
          }
        } else {
          ha.state = ha.ekf->update(z4);
          matched = true;
          high_nis_streak_ = 0;
          if (maneuver_suppress_left_ > 0) --maneuver_suppress_left_;
          diagnostic.reason = Diagnostic::MATCHED;
        }

        if (matched) {
          clampSpinHypothesis(ha);
          auto & hb = spin_hypos_[1 - active_spin_idx_];
          hb.state = ha.state;
          hb.another_r = ha.another_r;
          hb.d_za = ha.d_za;
          hb.d_zc = ha.d_zc;
          hb.ekf->setStateAndCovariance(ha.state, ha.ekf->covariance());

          plate_state_ = plate_kf_->update(Eigen::Vector3d(p.x, p.y, p.z));
          tracked_armor = *selected;
          last_yaw_ = psi_sel;
          last_matched_theta_abs_ = theta_abs_cur;
          last_matched_plate_pos_ = cur_pos;
          has_matched_plate_pos_ = true;
          measurement = z4;

          // 停旋平滑回退：连续 >1.2s 无换板且角速度衰减 <0.60 rad/s 时切回模态 A 零耦合直跟
          if (
            last_jump_stamp_ > 0.0 && (stamp - last_jump_stamp_) > 1.2 &&
            std::abs(ha.state(7)) < 0.60) {
            spin_active_ = false;
            confirmed_spin_sign_ = 0.0;
          }
        }
      } else {
        high_nis_streak_ = 0;
        diagnostic.reason = min_position_diff >= max_match_distance_ ? Diagnostic::POSITION_GATE
                                                                     : Diagnostic::YAW_GATE;
      }
    }
  } else {
    high_nis_streak_ = 0;
    (void)same_id_count;
  }

  if (
    !plate_state_.allFinite() || !plate_kf_->covariance().allFinite() ||
    !spin_hypos_[0].state.allFinite() || !spin_hypos_[0].ekf->covariance().allFinite() ||
    !spin_hypos_[1].state.allFinite() || !spin_hypos_[1].ekf->covariance().allFinite()) {
    reset();
    diagnostic.reason = Diagnostic::INVALID_TIME;
    diagnostic.state = tracker_state;
    return;
  }

  if (spin_active_) {
    clampSpinHypothesis(spin_hypos_[active_spin_idx_]);
    exportSpinHypothesisToTarget(spin_hypos_[active_spin_idx_]);
  } else {
    exportPlateStateToTarget(last_yaw_);
  }

  const bool was_temporarily_lost = tracker_state == TEMP_LOST;
  const bool observed = matched || jumped;
  if (observed) {
    last_match_stamp_ = stamp;
    diagnostic.since_last_match = 0;
    if (tracker_state == DETECTING) {
      ++detect_count_;
      if (detect_count_ > tracking_thres) {
        tracker_state = TRACKING;
        detect_count_ = 0;
      } else if (!jumped) {
        diagnostic.reason = Diagnostic::CONFIRMING;
      }
    } else {
      tracker_state = TRACKING;
    }
  } else if (tracker_state == DETECTING) {
    reset();
  } else {
    tracker_state = TEMP_LOST;
  }
  diagnostic.measurement_matched = matched;
  diagnostic.resumed = observed && was_temporarily_lost;
  diagnostic.prediction_only =
    !observed && tracker_state == TEMP_LOST && diagnostic.reason != Diagnostic::ARMOR_JUMP;
  diagnostic.state = tracker_state;
  if (tracker_state != LOST) last_update_stamp_ = stamp;
}

void Tracker::update(const Armors::SharedPtr & armors_msg) noexcept
{
  diagnostic = Diagnostic{};
  diagnostic.header = armors_msg->header;
  diagnostic.position_residual = diagnostic.yaw_residual = -1;
  diagnostic.nis = -1;
  const double stamp = stampSeconds(armors_msg->header);
  const double elapsed = stamp - last_update_stamp_;
  if (!std::isfinite(stamp) || stamp <= 0 || !std::isfinite(elapsed) || elapsed <= 0) {
    reset();
    diagnostic.reason = Diagnostic::INVALID_TIME;
    diagnostic.state = tracker_state;
    return;
  }
  const double age = stamp - last_match_stamp_;
  if (elapsed > max_prediction_gap || age > lost_time_thres) {
    const auto reason = elapsed > max_prediction_gap ? Diagnostic::GAP_RESET : Diagnostic::TIMEOUT;
    init(armors_msg);
    diagnostic.reason = reason;
    return;
  }

  const bool use_imm = imm_enabled && plate_kf_ && spin_hypos_[0].ekf && spin_hypos_[1].ekf;
  if (use_imm) {
    updateImm(armors_msg, stamp, elapsed, age);
    return;
  }

  dt_ = elapsed;
  diagnostic.dt = dt_;
  diagnostic.since_last_match = age;
  ekf->setPredictFunc(Predict{
    dt_, tracked_id == "outpost" ? MotionModel::CONSTANT_ROTATION : MotionModel::CONSTANT_VEL_ROT});
  target_state = ekf->predict();
  const auto predicted_position = getArmorPositionFromState(target_state);
  const Armor * selected = nullptr;
  double min_position_diff = DBL_MAX, selected_yaw = 0, yaw_diff = DBL_MAX;
  int same_id_count = 0;
  for (const auto & armor : armors_msg->armors) {
    if (armor.number != tracked_id || !finiteArmor(armor)) continue;
    ++same_id_count;
    const auto & p = armor.pose.position;
    const double error = (predicted_position - Eigen::Vector3d(p.x, p.y, p.z)).norm();
    if (error < min_position_diff) {
      selected = &armor;
      min_position_diff = error;
      selected_yaw = yawNear(armor, target_state(6));
      yaw_diff = std::abs(selected_yaw - target_state(6));
    }
  }
  diagnostic.reason = armors_msg->armors.empty() ? Diagnostic::NO_INPUT : Diagnostic::NO_SAME_ID;
  bool matched = false;
  bool jumped = false;
  if (selected) {
    diagnostic.position_residual = min_position_diff;
    diagnostic.yaw_residual = yaw_diff;
    if (min_position_diff < max_match_distance_ && yaw_diff < max_match_yaw_diff_) {
      tracked_armor = *selected;
      last_yaw_ = selected_yaw;
      const auto & p = selected->pose.position;
      measurement = Eigen::Vector4d(p.x, p.y, p.z, selected_yaw);
      if (nis_gate_enabled) {
        const auto gated = ekf->updateGated(measurement, nis_threshold);
        diagnostic.nis = gated.nis;
        if (gated.accepted) {
          target_state = gated.state;
          matched = true;
          high_nis_streak_ = 0;
          if (maneuver_suppress_left_ > 0) --maneuver_suppress_left_;
          diagnostic.reason = Diagnostic::MATCHED;
        } else {
          ++high_nis_streak_;
          if (
            adaptive_nis_maneuver && maneuver_nis_streak_thres >= 2 &&
            high_nis_streak_ >= maneuver_nis_streak_thres && yaw_diff <= 0.45 &&
            min_position_diff <= 0.30) {
            const double r = target_state(8);
            const double yaw = target_state(6);
            target_state(0) = p.x + r * std::cos(yaw);
            target_state(2) = p.y + r * std::sin(yaw);
            target_state(4) = p.z - target_state(9);
            target_state(1) *= 0.15;
            target_state(3) *= 0.15;
            target_state(5) = 0.0;
            ekf->setState(target_state);
            for (const int pos_idx : {0, 2, 4}) {
              ekf->resetStateVariance(pos_idx, 1.5e-3);
            }
            const double vel_var =
              std::clamp(0.01 * std::max(2.0, maneuver_vel_cov_scale), 0.04, 0.25);
            for (const int vel_idx : {1, 3}) {
              ekf->resetStateVariance(vel_idx, vel_var);
            }
            ekf->resetStateVariance(5, 0.02);
            matched = true;
            high_nis_streak_ = 0;
            maneuver_suppress_left_ = std::max(0, maneuver_fire_suppress_frames);
            diagnostic.reason = Diagnostic::MATCHED;
          } else {
            diagnostic.reason = Diagnostic::INNOVATION_GATE;
          }
        }
      } else {
        target_state = ekf->update(measurement);
        matched = true;
        high_nis_streak_ = 0;
        if (maneuver_suppress_left_ > 0) --maneuver_suppress_left_;
        diagnostic.reason = Diagnostic::MATCHED;
      }
    } else if (
      same_id_count == 1 && yaw_diff > max_match_yaw_diff_ &&
      (!armor_jump_guard ||
       (min_position_diff < max_match_distance_ && std::abs(yaw_diff) <= max_armor_jump_yaw))) {
      tracked_armor = *selected;
      const auto & p = selected->pose.position;
      measurement = Eigen::Vector4d(p.x, p.y, p.z, selected_yaw);
      handleArmorJump(*selected);
      jumped = true;
      high_nis_streak_ = 0;
      diagnostic.reason = Diagnostic::ARMOR_JUMP;
    } else {
      high_nis_streak_ = 0;
      diagnostic.reason =
        min_position_diff >= max_match_distance_ ? Diagnostic::POSITION_GATE : Diagnostic::YAW_GATE;
    }
  } else {
    high_nis_streak_ = 0;
  }
  if (!target_state.allFinite() || !ekf->covariance().allFinite()) {
    reset();
    diagnostic.reason = Diagnostic::INVALID_TIME;
    diagnostic.state = tracker_state;
    return;
  }
  bool clamped = false;
  auto clampState = [&](int index, double lower, double upper) {
    if (target_state(index) < lower || target_state(index) > upper) {
      target_state(index) = std::clamp(target_state(index), lower, upper);
      clamped = true;
    }
  };
  clampState(1, -max_linear_velocity, max_linear_velocity);
  clampState(3, -max_linear_velocity, max_linear_velocity);
  clampState(5, -max_z_velocity, max_z_velocity);
  clampState(7, -max_angular_velocity, max_angular_velocity);
  const double r_old = target_state(8);
  const double r_clamped = std::clamp(r_old, 0.18, 0.34);
  if (r_clamped != r_old) {
    const double dr = r_clamped - r_old;
    target_state(0) += dr * std::cos(target_state(6));
    target_state(2) += dr * std::sin(target_state(6));
    target_state(8) = r_clamped;
    clamped = true;
  }
  if (clamped) ekf->setState(target_state);
  const bool was_temporarily_lost = tracker_state == TEMP_LOST;
  const bool observed = matched || jumped;
  if (observed) {
    last_match_stamp_ = stamp;
    diagnostic.since_last_match = 0;
    if (tracker_state == DETECTING) {
      ++detect_count_;
      if (detect_count_ > tracking_thres) {
        tracker_state = TRACKING;
        detect_count_ = 0;
      } else if (!jumped) {
        diagnostic.reason = Diagnostic::CONFIRMING;
      }
    } else {
      tracker_state = TRACKING;
    }
  } else if (tracker_state == DETECTING) {
    reset();
  } else {
    tracker_state = TEMP_LOST;
  }
  diagnostic.measurement_matched = matched;
  diagnostic.resumed = observed && was_temporarily_lost;
  diagnostic.prediction_only =
    !observed && tracker_state == TEMP_LOST && diagnostic.reason != Diagnostic::ARMOR_JUMP;
  diagnostic.state = tracker_state;
  if (tracker_state != LOST) last_update_stamp_ = stamp;
}

void Tracker::initEKF(const Armor & a) noexcept
{
  double xa = a.pose.position.x;
  double ya = a.pose.position.y;
  double za = a.pose.position.z;
  last_yaw_ = 0;
  double yaw = orientationToYaw(a);

  // Set initial position at 0.2m behind the target
  target_state = Eigen::VectorXd::Zero(X_N);
  double r = 0.26;
  double xc = xa + r * cos(yaw);
  double yc = ya + r * sin(yaw);
  double zc = za;
  d_za = 0, d_zc = 0, another_r = r;
  target_state << xc, 0, yc, 0, zc, 0, yaw, 0, r, d_zc;

  ekf->reset(target_state);
}

void Tracker::handleArmorJump(const Armor & current_armor) noexcept
{
  double last_yaw = target_state(6);
  double yaw = orientationToYaw(current_armor);

  bool angle_jumped = false;
  if (std::abs(yaw - last_yaw) > 0.4) {
    // Armor angle also jumped, take this case as target spinning
    target_state(6) = yaw;
    angle_jumped = true;
    // Only 4 armors has 2 radius and height
    if (tracked_armors_num == ArmorsNum::NORMAL_4) {
      d_za = target_state(4) + target_state(9) - current_armor.pose.position.z;
      std::swap(target_state(8), another_r);
      d_zc = d_zc == 0 ? -d_za : 0;
      target_state(9) = d_zc;
    }
    FYT_DEBUG("armor_solver", "Armor Jump!");
  }

  auto p = current_armor.pose.position;
  Eigen::Vector3d current_p(p.x, p.y, p.z);
  Eigen::Vector3d infer_p = getArmorPositionFromState(target_state);
  bool center_reset = false;

  if ((current_p - infer_p).norm() > max_match_distance_) {
    // If the distance between the current armor and the inferred armor is too
    // large, the state is wrong, reset center position and velocity in the
    // state
    d_zc = 0;
    double r = target_state(8);
    target_state(0) = p.x + r * cos(yaw);  // xc
    target_state(1) = 0;                   // vxc
    target_state(2) = p.y + r * sin(yaw);  // yc
    target_state(3) = 0;                   // vyc
    target_state(4) = p.z;                 // zc
    target_state(5) = 0;                   // vzc
    target_state(9) = d_zc;                // d_zc
    center_reset = true;
    FYT_WARN("armor_solver", "State wrong!");
  }

  ekf->setState(target_state);
  // 换板仅释放新板偏航角方差并清零旧交叉项，保持已收敛的旋转角速度 v_yaw 与半径 r 稳定不跳变。
  if (angle_jumped) {
    ekf->resetStateVariance(6, 0.04);
  }
  if (center_reset) {
    for (const int pos_idx : {0, 2, 4}) {
      ekf->resetStateVariance(pos_idx, 2.0e-3);
    }
    for (const int vel_idx : {1, 3}) {
      ekf->resetStateVariance(vel_idx, 0.08);
    }
    ekf->resetStateVariance(5, 0.02);
    ekf->resetStateVariance(9, 1.0e-3);
  }
}

double Tracker::orientationToYaw(const Armor & a) noexcept
{
  // Make yaw change continuous (-pi~pi to -inf~inf) using gimbal-lock-free normal projection.
  const double yaw = last_yaw_ + angles::shortest_angular_distance(last_yaw_, rawArmorYaw(a));
  last_yaw_ = yaw;
  return yaw;
}

Eigen::Vector3d Tracker::getArmorPositionFromState(const Eigen::VectorXd & x) noexcept
{
  // Calculate predicted position of the current armor
  double xc = x(0), yc = x(2), za = x(4) + x(9);
  double yaw = x(6), r = x(8);
  double xa = xc - r * cos(yaw);
  double ya = yc - r * sin(yaw);
  return Eigen::Vector3d(xa, ya, za);
}

}  // namespace fyt::auto_aim
