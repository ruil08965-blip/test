// Copyright 2026. Licensed under the Apache License, Version 2.0.
//
// Stage 1 (<4m Priority) Pure Upper-Computer Optimization Regression Tests:
// 1. ARMOR_JUMP keeps tracker in TRACKING (no false TEMP_LOST drop) and inflates EKF covariance P.
// 2. Adaptive turnaround NIS gate rejects 1-frame outlier but quickly adapts on 2+ consistent
//    maneuver frames while raising transient fire-suppression flag.
// 3. Decoupled prediction_delay (T_shoot) vs controller_delay (T_gimbal): controller_delay leads
//    gimbal command without contaminating isOnTarget fire_advice!
// 4. Oblique cos(theta) fire-window shrinkage & TRACKING_CENTER 4-armor phase-gated firing
//    ("守株待兔": fires ONLY when an oncoming plate crosses the barrel intercept window, never
//    blind-spraying into inter-plate gaps).
// 5. Muzzle forward offset eliminates close-range (<2m) vertical over-elevation bias.

#include <gtest/gtest.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_ros/buffer.h>

#include <cmath>
#include <filesystem>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "armor_solver/armor_solver.hpp"
#include "armor_solver/armor_tracker.hpp"
#include "rm_utils/logger/log.hpp"

namespace fyt::auto_aim
{
namespace
{
constexpr double kDegToRad = M_PI / 180.0;

void ensureLogger()
{
  static bool registered = false;
  if (registered) return;
  logger::LoggerPool::registerLogger(
    "armor_solver", (std::filesystem::temp_directory_path() / "stage1_4m_test").string(),
    logger::LogLevel::ERROR);
  registered = true;
}

std::unique_ptr<RobotStateEKF> makeFilter(std::function<double()> dt)
{
  return std::make_unique<RobotStateEKF>(
    Predict{0.01}, Measure{}, [dt]() { return processNoise(dt(), 15, 15, 8, 15, 80, 80); },
    [](const auto &) { return (Eigen::Matrix4d::Identity() * 4e-4).eval(); },
    Eigen::Matrix<double, X_N, X_N>::Identity());
}

std::unique_ptr<Tracker> makeTracker(bool nis_gate = true, double nis_threshold = 25.0)
{
  ensureLogger();
  auto tracker = std::make_unique<Tracker>(0.5, 1.0);
  tracker->tracking_thres = 0;
  tracker->lost_time_thres = 0.12;
  tracker->nis_gate_enabled = nis_gate;
  tracker->nis_threshold = nis_threshold;
  auto * ptr = tracker.get();
  tracker->ekf = makeFilter([ptr]() { return ptr->prediction_dt(); });
  return tracker;
}

Tracker::Armors::SharedPtr makeArmorFrame(
  double stamp, double x, double y, double z = 0.25, double yaw = 0.0)
{
  auto msg = std::make_shared<Tracker::Armors>();
  msg->header.frame_id = "odom";
  const auto ns = static_cast<int64_t>(std::llround(stamp * 1e9));
  msg->header.stamp.sec = static_cast<int32_t>(ns / 1000000000LL);
  msg->header.stamp.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
  Tracker::Armor armor;
  armor.type = "small";
  armor.number = "7";
  armor.pose.position.x = x;
  armor.pose.position.y = y;
  armor.pose.position.z = z;
  armor.pose.orientation.z = std::sin(yaw / 2.0);
  armor.pose.orientation.w = std::cos(yaw / 2.0);
  msg->armors.push_back(armor);
  return msg;
}

std::shared_ptr<tf2_ros::Buffer> makeStampedGimbalBuffer(
  const rclcpp::Clock::SharedPtr & clock, const rclcpp::Time & stamp, double yaw_deg,
  double pitch_deg = 0.0)
{
  auto buffer = std::make_shared<tf2_ros::Buffer>(clock);
  geometry_msgs::msg::TransformStamped tf;
  tf.header.stamp = stamp;
  tf.header.frame_id = "odom";
  tf.child_frame_id = "aim_link";
  tf2::Quaternion q;
  q.setRPY(0.0, -pitch_deg * kDegToRad, yaw_deg * kDegToRad);
  tf.transform.rotation.x = q.x();
  tf.transform.rotation.y = q.y();
  tf.transform.rotation.z = q.z();
  tf.transform.rotation.w = q.w();
  buffer->setTransform(tf, "test", false);
  return buffer;
}

TEST(Stage1TrackerTest, ArmorJumpStaysInTrackingAndInflatesYawCovariance)
{
  auto tracker = makeTracker(false);
  tracker->init(makeArmorFrame(1.00, 2.2, 0.0, 0.25, 0.0));
  for (int k = 1; k <= 8; ++k) {
    tracker->update(makeArmorFrame(1.00 + k * 0.01, 2.2, 0.0, 0.25, 0.0));
  }
  ASSERT_EQ(tracker->tracker_state, Tracker::TRACKING);
  const double converged_yaw_var = tracker->ekf->covariance()(6, 6);
  EXPECT_LT(converged_yaw_var, 0.01);

  // Plate switch (+1.2 rad yaw jump within position gate): must stay TRACKING, NOT drop to TEMP_LOST!
  tracker->update(makeArmorFrame(1.09, 2.25, -0.15, 0.25, 1.2));
  EXPECT_EQ(tracker->diagnostic.reason, rm_interfaces::msg::TrackerDiagnostics::ARMOR_JUMP);
  EXPECT_EQ(tracker->tracker_state, Tracker::TRACKING);
  EXPECT_DOUBLE_EQ(tracker->diagnostic.since_last_match, 0.0);
  EXPECT_GE(tracker->ekf->covariance()(6, 6), 0.04);
  EXPECT_TRUE(tracker->ekf->covariance().allFinite());
}

TEST(Stage1TrackerTest, AdaptiveNisRejectsSingleOutlierButAdaptsToRealTurnaround)
{
  auto tracker = makeTracker(true, 15.0);
  // Establish steady +1.2 m/s rightward motion along Y
  tracker->init(makeArmorFrame(1.00, 2.5, 0.00));
  for (int k = 1; k <= 12; ++k) {
    const double t = 1.00 + k * 0.01;
    tracker->update(makeArmorFrame(t, 2.5, 1.2 * (t - 1.00)));
  }
  ASSERT_EQ(tracker->tracker_state, Tracker::TRACKING);
  EXPECT_GT(tracker->target_state(3), 0.8);

  // Target hits rail endpoint at y = 0.144 and reverses sharply at -1.2 m/s!
  // Frame 1 after reversal with jump large enough to exceed NIS=15 (still inside 0.5m match gate):
  tracker->update(makeArmorFrame(1.13, 2.5, 0.02));
  EXPECT_EQ(tracker->diagnostic.reason, rm_interfaces::msg::TrackerDiagnostics::INNOVATION_GATE);
  EXPECT_FALSE(tracker->is_maneuvering());

  // Frame 2 confirms real turnaround at y = 0.008 -> adaptive maneuver triggers, accepts measurement,
  // raises transient fire suppression, and stays in TRACKING!
  tracker->update(makeArmorFrame(1.14, 2.5, 0.008));
  EXPECT_EQ(tracker->diagnostic.reason, rm_interfaces::msg::TrackerDiagnostics::MATCHED);
  EXPECT_EQ(tracker->tracker_state, Tracker::TRACKING);
  EXPECT_TRUE(tracker->is_maneuvering());

  // After 2 normal post-turnaround frames, transient fire suppression clears automatically.
  tracker->update(makeArmorFrame(1.15, 2.5, -0.004));
  tracker->update(makeArmorFrame(1.16, 2.5, -0.016));
  EXPECT_FALSE(tracker->is_maneuvering());
  EXPECT_LT(tracker->target_state(3), 0.2);
}

TEST(Stage1SolverTest, ControllerDelayLeadsCommandWithoutContaminatingIsOnTarget)
{
  ensureLogger();
  rclcpp::NodeOptions options;
  options.parameter_overrides({
    rclcpp::Parameter("solver.gravity", 0.0),
    rclcpp::Parameter("solver.bullet_speed", 1000.0),  // ~0ms t_fly to isolate delays cleanly
    rclcpp::Parameter("solver.shooting_range_width", 0.14),
    rclcpp::Parameter("solver.shooting_range_height", 0.14),
    rclcpp::Parameter("solver.prediction_delay", 0.0),
    rclcpp::Parameter("solver.controller_delay", 0.050),  // 50ms servo lead!
    rclcpp::Parameter("filter.alpha", 1.0),
  });
  auto node = std::make_shared<rclcpp::Node>("test_decoupled_delay_node", options);
  Solver solver(node);
  const auto t0 = node->now();

  // Moving target at x=2.5m, y=0.0m (hit_yaw = 0.0 deg!), moving +Y at 2.5 m/s (~57.3 deg/s).
  // Over controller_delay = 50ms, command lead is atan2(0.125, 2.5) = +2.862 deg (outside ±1.60 deg fire window!).
  rm_interfaces::msg::Target target;
  target.header.stamp = t0;
  target.header.frame_id = "odom";
  target.tracking = true;
  target.id = "1";
  target.armors_num = 1;
  target.position.x = 2.5;
  target.position.y = 0.0;
  target.position.z = 0.0;
  target.velocity.y = 2.5;
  target.yaw = 0.0;
  target.radius_1 = 0.0;
  target.radius_2 = 0.0;

  // Physical gimbal is aimed DEAD ON the actual intercept angle (0.0 deg), lagging cmd_yaw (+2.86 deg) by 50ms.
  // Before decoupling: isOnTarget compared 0.0 deg vs +2.86 deg -> FALSE (refused to fire when barrel was dead-on!).
  // After decoupling : cmd.yaw leads at +2.86 deg AND cmd.fire_advice is TRUE!
  solver.set_interrupted();
  auto on_hit_buf = makeStampedGimbalBuffer(node->get_clock(), t0, 0.0, 0.0);
  const auto cmd_on_hit = solver.solve(target, t0, on_hit_buf);
  EXPECT_GT(cmd_on_hit.yaw, 2.5);
  EXPECT_TRUE(cmd_on_hit.fire_advice);

  // Conversely, if physical gimbal were pointing at +2.86 deg (ahead of hit_yaw = 0.0 deg by 2.86 deg > 1.60 deg),
  // fire_advice MUST be FALSE!
  solver.set_interrupted();
  auto ahead_buf = makeStampedGimbalBuffer(node->get_clock(), t0, 2.86, 0.0);
  const auto cmd_ahead = solver.solve(target, t0, ahead_buf);
  EXPECT_FALSE(cmd_ahead.fire_advice);
}

TEST(Stage1SolverTest, TrackingCenterPhaseGateFiresOnlyWhenArmorCrossesLineOfFire)
{
  ensureLogger();
  rclcpp::NodeOptions options;
  options.parameter_overrides({
    rclcpp::Parameter("solver.gravity", 0.0),
    rclcpp::Parameter("solver.bullet_speed", 1000.0),
    rclcpp::Parameter("solver.shooting_range_width", 0.145),
    rclcpp::Parameter("solver.shooting_range_height", 0.145),
    rclcpp::Parameter("solver.max_tracking_v_yaw", 4.0),
    rclcpp::Parameter("solver.prediction_delay", 0.0),
    rclcpp::Parameter("solver.controller_delay", 0.0),
    rclcpp::Parameter("filter.alpha", 1.0),
  });
  auto node = std::make_shared<rclcpp::Node>("test_center_phase_gate_node", options);
  Solver solver(node);
  const auto t0 = node->now();
  // Gimbal aimed steady at robot center (0.0 deg, 0.0 deg)
  auto center_buf = makeStampedGimbalBuffer(node->get_clock(), t0, 0.0, 0.0);

  rm_interfaces::msg::Target spinner;
  spinner.header.stamp = t0;
  spinner.header.frame_id = "odom";
  spinner.tracking = true;
  spinner.id = "7";
  spinner.armors_num = 4;
  spinner.position.x = 2.4;
  spinner.position.y = 0.0;
  spinner.position.z = 0.0;
  spinner.v_yaw = 6.5;  // > 4.0 rad/s -> transitions to TRACKING_CENTER
  spinner.radius_1 = 0.25;
  spinner.radius_2 = 0.25;

  // Drive into TRACKING_CENTER at 45-deg inter-plate gap phase (yaw = 45 deg: plates at ±45, ±135 deg)
  spinner.yaw = 45.0 * kDegToRad;
  solver.set_interrupted();
  rm_interfaces::msg::GimbalCmd gap_cmd;
  for (int i = 0; i < 8; ++i) {
    const auto ti = t0 + rclcpp::Duration::from_seconds(i * 0.004);
    spinner.header.stamp = ti;
    gap_cmd = solver.solve(spinner, ti, center_buf);
  }
  ASSERT_EQ(solver.state, Solver::TRACKING_CENTER);
  // Gimbal commands steady 0.0 deg (center lock), AND suppresses fire during the 45-deg gap!
  EXPECT_NEAR(gap_cmd.yaw, 0.0, 0.05);
  EXPECT_FALSE(gap_cmd.fire_advice);

  // Now plate rotates into front intercept phase (yaw = 2.0 deg -> front plate at y = -0.25*sin(2 deg) = -0.87 cm)!
  const auto t_hit_phase = t0 + rclcpp::Duration::from_seconds(0.040);
  spinner.header.stamp = t_hit_phase;
  spinner.yaw = 2.0 * kDegToRad;
  const auto hit_cmd = solver.solve(spinner, t_hit_phase, center_buf);
  EXPECT_EQ(solver.state, Solver::TRACKING_CENTER);
  EXPECT_NEAR(hit_cmd.yaw, 0.0, 0.05);
  EXPECT_TRUE(hit_cmd.fire_advice);
}

TEST(Stage1SolverTest, MuzzleOffsetReducesCloseRangeOverElevation)
{
  ensureLogger();
  auto makeSolverWithMuzzle = [](const char * name, double muzzle_m) {
    rclcpp::NodeOptions opts;
    opts.parameter_overrides({
      rclcpp::Parameter("solver.compensator_type", "resistance"),
      rclcpp::Parameter("solver.gravity", 9.8),
      rclcpp::Parameter("solver.bullet_speed", 21.0),
      rclcpp::Parameter("solver.resistance", 0.092),
      rclcpp::Parameter("solver.muzzle_offset", muzzle_m),
      rclcpp::Parameter("filter.alpha", 1.0),
    });
    auto n = std::make_shared<rclcpp::Node>(name, opts);
    return std::make_pair(n, std::make_unique<Solver>(n));
  };

  auto [n0, s0] = makeSolverWithMuzzle("test_muzzle_zero", 0.0);
  auto [n1, s1] = makeSolverWithMuzzle("test_muzzle_26cm", 0.26);
  const auto t0 = n0->now();
  rm_interfaces::msg::Target close_target;
  close_target.header.stamp = t0;
  close_target.header.frame_id = "odom";
  close_target.tracking = true;
  close_target.id = "3";
  close_target.armors_num = 1;
  close_target.position.x = 1.78;
  close_target.position.y = 0.0;
  close_target.position.z = 0.0;
  close_target.radius_1 = 0.0;

  s0->set_interrupted();
  s1->set_interrupted();
  const auto cmd0 = s0->solve(close_target, t0, makeStampedGimbalBuffer(n0->get_clock(), t0, 0.0));
  const auto cmd1 = s1->solve(close_target, t0, makeStampedGimbalBuffer(n1->get_clock(), t0, 0.0));
  // Deducting 0.26m barrel length shortens 1.78m air flight to 1.52m, lowering over-elevation by ~0.2..0.5 deg!
  EXPECT_GT(cmd0.pitch, cmd1.pitch);
  EXPECT_GT(cmd0.pitch - cmd1.pitch, 0.15);
  EXPECT_LT(cmd0.pitch - cmd1.pitch, 0.65);
}

std::unique_ptr<Tracker> makeImmTracker(bool nis_gate = true, double nis_threshold = 35.0)
{
  ensureLogger();
  auto tracker = std::make_unique<Tracker>(0.5, 1.0);
  tracker->imm_enabled = true;
  tracker->tracking_thres = 0;
  tracker->lost_time_thres = 0.12;
  tracker->nis_gate_enabled = nis_gate;
  tracker->nis_threshold = nis_threshold;
  auto * ptr = tracker.get();

  Eigen::Matrix<double, X_N, X_N> p0_spin = Eigen::Matrix<double, X_N, X_N>::Zero();
  p0_spin(0, 0) = 0.01;
  p0_spin(1, 1) = 0.25;
  p0_spin(2, 2) = 0.01;
  p0_spin(3, 3) = 0.25;
  p0_spin(4, 4) = 0.005;
  p0_spin(5, 5) = 0.04;
  p0_spin(6, 6) = 0.04;
  p0_spin(7, 7) = 4.00;
  p0_spin(8, 8) = 0.0016;
  p0_spin(9, 9) = 0.0016;

  Eigen::Matrix<double, PX_N, PX_N> p0_plate = Eigen::Matrix<double, PX_N, PX_N>::Zero();
  p0_plate(0, 0) = 0.01;
  p0_plate(1, 1) = 0.25;
  p0_plate(2, 2) = 0.01;
  p0_plate(3, 3) = 0.25;
  p0_plate(4, 4) = 0.005;
  p0_plate(5, 5) = 0.04;

  auto spin_q = [ptr]() {
    return processNoise(ptr->prediction_dt(), 15.0, 15.0, 8.0, 15.0, 2.0, 2.0);
  };
  auto spin_r = [](const Eigen::Matrix<double, Z_N, 1> &) {
    Eigen::Matrix4d r = Eigen::Matrix4d::Identity() * 4e-4;
    r(3, 3) = 1.2e-2;
    return r;
  };
  auto plate_q = [ptr]() { return plateProcessNoise(ptr->prediction_dt(), 15.0, 15.0, 8.0); };
  auto plate_r = [](const Eigen::Matrix<double, PZ_N, 1> &) {
    return (Eigen::Matrix3d::Identity() * 4e-4).eval();
  };

  tracker->ekf = std::make_unique<RobotStateEKF>(Predict{0.01}, Measure{}, spin_q, spin_r, p0_spin);
  tracker->initImmFilters(spin_q, spin_r, p0_spin, plate_q, plate_r, p0_plate);
  return tracker;
}

TEST(ImmTrackerTest, ModeAIgnoresAlternatingPnpMirrorYawOnStaticAndTranslatingTargets)
{
  auto tracker = makeImmTracker(true, 35.0);
  // 1) Static plate at (2.4, 0.0, 0.25) with PnP violently flipping yaw between +32 deg and -32 deg every frame:
  //    Mode A must stay decoupled (radius=0, v_yaw=0), zero fake ARMOR_JUMP, position jitter < 1 mm!
  tracker->init(makeArmorFrame(1.00, 2.4, 0.0, 0.25, 32.0 * kDegToRad));
  for (int k = 1; k <= 25; ++k) {
    const double t = 1.00 + k * 0.01;
    const double flip_yaw = ((k % 2 == 0) ? 32.0 : -32.0) * kDegToRad;
    tracker->update(makeArmorFrame(t, 2.4, 0.0, 0.25, flip_yaw));
    EXPECT_FALSE(tracker->is_spinning());
    EXPECT_NE(tracker->diagnostic.reason, rm_interfaces::msg::TrackerDiagnostics::ARMOR_JUMP);
  }
  ASSERT_EQ(tracker->tracker_state, Tracker::TRACKING);
  EXPECT_DOUBLE_EQ(tracker->target_state(8), 0.0);
  EXPECT_DOUBLE_EQ(tracker->target_state(7), 0.0);
  EXPECT_NEAR(tracker->target_state(0), 2.4, 1e-3);
  EXPECT_NEAR(tracker->target_state(2), 0.0, 1e-3);
  EXPECT_NEAR(tracker->target_state(3), 0.0, 1e-2);

  // 2) Translating plate (+1.4 m/s along Y) also suffering alternating ±28 deg PnP mirror flips:
  for (int k = 1; k <= 20; ++k) {
    const double t = 1.25 + k * 0.01;
    const double y = 1.4 * (k * 0.01);
    const double sight = std::atan2(y, 2.4);
    const double flip_yaw = sight + ((k % 2 == 0) ? 28.0 : -28.0) * kDegToRad;
    tracker->update(makeArmorFrame(t, 2.4, y, 0.25, flip_yaw));
    EXPECT_FALSE(tracker->is_spinning());
  }
  EXPECT_DOUBLE_EQ(tracker->target_state(8), 0.0);
  EXPECT_NEAR(tracker->target_state(3), 1.4, 0.18);
}

TEST(ImmTrackerTest, DualHypothesesResolveTrueSpinDirectionUnder100PercentMirrorCorruptedPnp)
{
  // Test BOTH CCW (+5.5 rad/s) and CW (-6.5 rad/s), and even with simultaneous translational velocity
  // (simulating sentry motion in odom frame), while corrupting 100% of PnP yaws to the WRONG mirror branch!
  for (const double true_wz : {5.5, -6.5}) {
    auto tracker = makeImmTracker(true, 35.0);
    const double r_true = 0.25;
    const double vx_c = -0.35;
    const double vy_c = 0.65;
    const double dt = 0.01;
    // Start at worst-case late entry phase (+36 deg for CCW, -36 deg for CW) so Jump #1 happens quickly!
    const double psi0 = (true_wz > 0.0 ? 36.0 : -36.0) * kDegToRad;
    bool initialized = false;
    int jump_count = 0;

    for (int step = 0; step < 80; ++step) {
      const double t = 2.00 + step * dt;
      const double xc = 2.60 + vx_c * (step * dt);
      const double yc = -0.20 + vy_c * (step * dt);
      const double base_yaw = psi0 + true_wz * (step * dt);

      // Pick the front-most visible armor among the 4 plates (|oblique| <= 52 deg)
      int vis_idx = -1;
      double best_obl = 1e9;
      double ax = 0.0, ay = 0.0, psi_true = 0.0;
      for (int i = 0; i < 4; ++i) {
        const double pyaw = base_yaw + i * (M_PI / 2.0);
        const double cand_x = xc - r_true * std::cos(pyaw);
        const double cand_y = yc - r_true * std::sin(pyaw);
        const double alpha = std::atan2(cand_y, cand_x);
        const double obl = std::abs(angles::shortest_angular_distance(alpha, pyaw));
        if (obl < best_obl) {
          best_obl = obl;
          vis_idx = i;
          ax = cand_x;
          ay = cand_y;
          psi_true = pyaw;
        }
      }
      ASSERT_GE(vis_idx, 0);
      // Corrupt PnP yaw onto the opposite symmetric mirror branch: psi_corrupt = 2*alpha - psi_true!
      const double alpha = std::atan2(ay, ax);
      const double psi_mirror_corrupt = 2.0 * alpha - psi_true;
      auto frame = makeArmorFrame(t, ax, ay, 0.25, psi_mirror_corrupt);

      if (!initialized) {
        tracker->init(frame);
        initialized = true;
      } else {
        tracker->update(frame);
        if (tracker->diagnostic.reason == rm_interfaces::msg::TrackerDiagnostics::ARMOR_JUMP) {
          ++jump_count;
        }
      }
    }

    EXPECT_TRUE(tracker->is_spinning()) << "true_wz=" << true_wz;
    EXPECT_GE(jump_count, 2) << "true_wz=" << true_wz;
    // Must converge to exact spin sign & magnitude (NEVER flipped to -true_wz!) and true moving center!
    EXPECT_GT(tracker->target_state(7) * true_wz, 0.0) << "Spin sign flipped for wz=" << true_wz;
    EXPECT_NEAR(tracker->target_state(7), true_wz, 1.0) << "true_wz=" << true_wz;
    const double t_end_dt = 79 * dt;
    EXPECT_NEAR(tracker->target_state(0), 2.60 + vx_c * t_end_dt, 0.08) << "true_wz=" << true_wz;
    EXPECT_NEAR(tracker->target_state(2), -0.20 + vy_c * t_end_dt, 0.08) << "true_wz=" << true_wz;
    EXPECT_NEAR(tracker->target_state(8), r_true, 0.06) << "true_wz=" << true_wz;
  }
}

}  // namespace
}  // namespace fyt::auto_aim

int main(int argc, char ** argv)
{
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
