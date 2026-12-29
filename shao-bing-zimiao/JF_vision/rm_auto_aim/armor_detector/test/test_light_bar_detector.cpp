// Copyright 2026. Licensed under the Apache License, Version 2.0.
#include <gtest/gtest.h>

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

#include "armor_detector/armor_detector.hpp"
#include "armor_detector/light_bar_detector.hpp"
#include "armor_detector/target_geometry.hpp"

using fyt::EnemyColor;
using namespace fyt::auto_aim;

namespace
{
constexpr double kPi = 3.14159265358979323846;

void drawRotatedBar(
  cv::Mat & rgb, cv::Point2f center, double length, double width, double angle_rad,
  const cv::Scalar & color_rgb)
{
  const cv::Point2f axis(
    static_cast<float>(std::sin(angle_rad)), static_cast<float>(-std::cos(angle_rad)));
  const cv::Point2f normal(-axis.y, axis.x);
  const float hl = static_cast<float>(0.5 * length);
  const float hw = static_cast<float>(0.5 * width);
  const std::vector<cv::Point> poly = {
    cv::Point(
      cvRound((center - hl * axis - hw * normal).x), cvRound((center - hl * axis - hw * normal).y)),
    cv::Point(
      cvRound((center + hl * axis - hw * normal).x), cvRound((center + hl * axis - hw * normal).y)),
    cv::Point(
      cvRound((center + hl * axis + hw * normal).x), cvRound((center + hl * axis + hw * normal).y)),
    cv::Point(
      cvRound((center - hl * axis + hw * normal).x), cvRound((center - hl * axis + hw * normal).y)),
  };
  cv::fillConvexPoly(rgb, poly, color_rgb, cv::LINE_AA);
}
}  // namespace

TEST(LightBarDetector, DetectsRedAndBlueTwoBarPlatesWithExactCornerOrderAndCenter)
{
  LightBarDetector detector;
  for (const EnemyColor color : {EnemyColor::RED, EnemyColor::BLUE}) {
    cv::Mat rgb(1080, 1440, CV_8UC3, cv::Scalar(12, 12, 12));
    const cv::Scalar bar_color =
      color == EnemyColor::RED ? cv::Scalar(245, 18, 18) : cv::Scalar(18, 18, 245);
    const cv::Point2f left_c(640.0f, 540.0f);
    const cv::Point2f right_c(800.0f, 540.0f);
    drawRotatedBar(rgb, left_c, 66.0, 12.0, 0.0, bar_color);
    drawRotatedBar(rgb, right_c, 66.0, 12.0, 0.0, bar_color);

    cv::Mat binary;
    rm_interfaces::msg::DebugArmors debug;
    const auto armors = detector.detect(rgb, color, {0.0f, -1.0f}, binary, debug);
    ASSERT_EQ(armors.size(), 1U);
    const auto & armor = armors.front();
    EXPECT_EQ(armor.number, "3");
    EXPECT_EQ(armor.type, ArmorType::SMALL);
    EXPECT_TRUE(armor.pose_points_valid);
    EXPECT_GT(armor.confidence, 0.7f);
    EXPECT_NEAR(armor.center.x, 720.0f, 1.5f);
    EXPECT_NEAR(armor.center.y, 540.0f, 1.5f);

    // Semantic order: P0=BL, P1=TL, P2=TR, P3=BR.
    EXPECT_LT(armor.corners[0].x, armor.corners[3].x);
    EXPECT_LT(armor.corners[1].x, armor.corners[2].x);
    EXPECT_GT(armor.corners[0].y, armor.corners[1].y);
    EXPECT_GT(armor.corners[3].y, armor.corners[2].y);
    EXPECT_NEAR(cv::norm(armor.corners[1] - armor.corners[0]), 66.0, 2.5);
    EXPECT_NEAR(cv::norm(armor.corners[2] - armor.corners[3]), 66.0, 2.5);
    EXPECT_NEAR(cv::norm(armor.corners[2] - armor.corners[1]), 160.0, 2.0);

    // Opposite enemy color must return empty.
    const EnemyColor opp = color == EnemyColor::RED ? EnemyColor::BLUE : EnemyColor::RED;
    EXPECT_TRUE(detector.detect(rgb, opp, {0.0f, -1.0f}, binary, debug).empty());
  }
}

TEST(LightBarDetector, WhitePlateOverexposedCoreAndWeakSpillReflectionHandledCleanly)
{
  cv::Mat rgb(720, 1280, CV_8UC3, cv::Scalar(40, 35, 30));
  // Bright white concentric metal panel between the two light bars.
  cv::rectangle(rgb, cv::Rect(520, 260, 240, 220), cv::Scalar(225, 225, 225), -1);
  // Left & right red bars with overexposed white LED cores in the center of each bar.
  drawRotatedBar(rgb, {545.0f, 370.0f}, 80.0, 14.0, 0.0, cv::Scalar(250, 20, 20));
  drawRotatedBar(rgb, {545.0f, 370.0f}, 50.0, 6.0, 0.0, cv::Scalar(255, 250, 248));
  drawRotatedBar(rgb, {735.0f, 370.0f}, 80.0, 14.0, 0.0, cv::Scalar(250, 20, 20));
  drawRotatedBar(rgb, {735.0f, 370.0f}, 50.0, 6.0, 0.0, cv::Scalar(255, 250, 248));
  // Weak red reflection spill on cardboard near left bar (low chroma diff vs bright LED peak).
  drawRotatedBar(rgb, {480.0f, 370.0f}, 70.0, 14.0, 0.0, cv::Scalar(165, 95, 90));

  LightBarDetector detector;
  cv::Mat binary;
  rm_interfaces::msg::DebugArmors debug;
  const auto armors = detector.detect(rgb, EnemyColor::RED, {0.0f, -1.0f}, binary, debug);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_NEAR(armors.front().center.x, 640.0f, 2.0f);
  EXPECT_NEAR(armors.front().center.y, 370.0f, 2.0f);
  EXPECT_EQ(binary.at<uint8_t>(370, 640), 0);  // White plate interior must stay background.
}

TEST(LightBarDetector, TiltedBarsRespectGravityUpAndSubpixelEndpoints)
{
  cv::Mat rgb(720, 1280, CV_8UC3, cv::Scalar(10, 10, 10));
  const double tilt_rad = 22.0 * kPi / 180.0;
  const cv::Point2f center(640.0f, 360.0f);
  const cv::Point2f right_vec(
    static_cast<float>(std::cos(tilt_rad)), static_cast<float>(std::sin(tilt_rad)));
  const cv::Point2f left_c = center - 85.0f * right_vec;
  const cv::Point2f right_c = center + 85.0f * right_vec;
  drawRotatedBar(rgb, left_c, 74.0, 12.0, tilt_rad, cv::Scalar(250, 15, 15));
  drawRotatedBar(rgb, right_c, 74.0, 12.0, tilt_rad, cv::Scalar(250, 15, 15));

  LightBarDetector detector;
  cv::Mat binary;
  rm_interfaces::msg::DebugArmors debug;
  const auto armors = detector.detect(rgb, EnemyColor::RED, {0.0f, -1.0f}, binary, debug);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_NEAR(armors.front().center.x, center.x, 1.5f);
  EXPECT_NEAR(armors.front().center.y, center.y, 1.5f);
  EXPECT_NEAR(cv::norm(armors.front().corners[1] - armors.front().corners[0]), 74.0, 2.0);
  EXPECT_NEAR(cv::norm(armors.front().corners[2] - armors.front().corners[1]), 170.0, 2.0);
}

TEST(LightBarDetector, MergesCollinearBrokenLedBeadSegments)
{
  cv::Mat rgb(720, 1280, CV_8UC3, cv::Scalar(10, 10, 10));
  // Left bar split into two collinear LED bead segments with an 8px dark gap.
  drawRotatedBar(rgb, {550.0f, 340.0f}, 34.0, 12.0, 0.0, cv::Scalar(250, 15, 15));
  drawRotatedBar(rgb, {550.0f, 382.0f}, 34.0, 12.0, 0.0, cv::Scalar(250, 15, 15));
  // Right bar continuous of full 76px length.
  drawRotatedBar(rgb, {730.0f, 361.0f}, 76.0, 12.0, 0.0, cv::Scalar(250, 15, 15));

  LightBarDetector detector;
  cv::Mat binary;
  rm_interfaces::msg::DebugArmors debug;
  const auto armors = detector.detect(rgb, EnemyColor::RED, {0.0f, -1.0f}, binary, debug);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_NEAR(armors.front().center.x, 640.0f, 2.0f);
  EXPECT_NEAR(armors.front().center.y, 361.0f, 2.0f);
  EXPECT_NEAR(cv::norm(armors.front().corners[1] - armors.front().corners[0]), 76.0, 3.0);
}

TEST(LightBarDetector, FourPlateTwoAdjacentFacesProducesTwoNonOverlappingArmors)
{
  cv::Mat rgb(720, 1280, CV_8UC3, cv::Scalar(10, 10, 10));
  // Face A: bars at x=460 and x=580 (aspect=1.76); Face B: bars at x=730 and x=850 (aspect=1.76).
  // Middle gap between faces (580 -> 730) is wider and must not steal bars from Face A/B.
  drawRotatedBar(rgb, {460.0f, 360.0f}, 68.0, 10.0, 0.0, cv::Scalar(250, 15, 15));
  drawRotatedBar(rgb, {580.0f, 360.0f}, 68.0, 10.0, 0.0, cv::Scalar(250, 15, 15));
  drawRotatedBar(rgb, {730.0f, 360.0f}, 68.0, 10.0, 0.0, cv::Scalar(250, 15, 15));
  drawRotatedBar(rgb, {850.0f, 360.0f}, 68.0, 10.0, 0.0, cv::Scalar(250, 15, 15));

  LightBarDetector detector;
  cv::Mat binary;
  rm_interfaces::msg::DebugArmors debug;
  const auto armors = detector.detect(rgb, EnemyColor::RED, {0.0f, -1.0f}, binary, debug);
  ASSERT_EQ(armors.size(), 2U);
  std::vector<float> centers = {armors[0].center.x, armors[1].center.x};
  std::sort(centers.begin(), centers.end());
  EXPECT_NEAR(centers[0], 520.0f, 2.0f);
  EXPECT_NEAR(centers[1], 790.0f, 2.0f);
}

TEST(LightBarDetector, OptionalCenterRingCheckAcceptsRingsAndRejectsBlankWall)
{
  LightBarParams params;
  params.center_check_enabled = true;
  LightBarDetector detector(params);

  // Scene 1: concentric dark rings on a white target panel between two red light bars.
  cv::Mat ring_scene(720, 1280, CV_8UC3, cv::Scalar(15, 15, 15));
  cv::rectangle(ring_scene, cv::Rect(530, 260, 220, 200), cv::Scalar(210, 210, 210), -1);
  for (const int r : {25, 48, 70}) {
    cv::circle(ring_scene, {640, 360}, r, cv::Scalar(30, 30, 30), 6, cv::LINE_AA);
  }
  drawRotatedBar(ring_scene, {545.0f, 360.0f}, 76.0, 12.0, 0.0, cv::Scalar(250, 15, 15));
  drawRotatedBar(ring_scene, {735.0f, 360.0f}, 76.0, 12.0, 0.0, cv::Scalar(250, 15, 15));

  cv::Mat binary;
  rm_interfaces::msg::DebugArmors debug;
  EXPECT_EQ(detector.detect(ring_scene, EnemyColor::RED, {0.0f, -1.0f}, binary, debug).size(), 1U);

  // Scene 2: same red light bars on a uniform gray wall (no concentric rings) -> rejected.
  cv::Mat blank_scene(720, 1280, CV_8UC3, cv::Scalar(90, 90, 90));
  drawRotatedBar(blank_scene, {545.0f, 360.0f}, 76.0, 12.0, 0.0, cv::Scalar(250, 15, 15));
  drawRotatedBar(blank_scene, {735.0f, 360.0f}, 76.0, 12.0, 0.0, cv::Scalar(250, 15, 15));
  EXPECT_TRUE(detector.detect(blank_scene, EnemyColor::RED, {0.0f, -1.0f}, binary, debug).empty());
}

TEST(LightBarDetector, TargetGeometryLightBarCentersOriginBetweenBars)
{
  const auto geom = TargetGeometry::lightBar(0.135, 0.055);
  const auto pts = geom.objectPoints<cv::Point3f>();
  ASSERT_EQ(pts.size(), 4U);
  EXPECT_NEAR(pts[0].x, 0.0f, 1e-6f);
  EXPECT_NEAR(pts[0].y, +0.0675f, 1e-6f);
  EXPECT_NEAR(pts[0].z, -0.0275f, 1e-6f);
  EXPECT_NEAR(pts[1].y, +0.0675f, 1e-6f);
  EXPECT_NEAR(pts[1].z, +0.0275f, 1e-6f);
  EXPECT_NEAR(pts[2].y, -0.0675f, 1e-6f);
  EXPECT_NEAR(pts[2].z, +0.0275f, 1e-6f);
  EXPECT_NEAR(pts[3].y, -0.0675f, 1e-6f);
  EXPECT_NEAR(pts[3].z, -0.0275f, 1e-6f);
  const cv::Point3f midpoint = 0.25f * (pts[0] + pts[1] + pts[2] + pts[3]);
  EXPECT_NEAR(midpoint.x, 0.0f, 1e-6f);
  EXPECT_NEAR(midpoint.y, 0.0f, 1e-6f);
  EXPECT_NEAR(midpoint.z, 0.0f, 1e-6f);
}

TEST(LightBarDetector, InvalidParametersThrow)
{
  {
    LightBarParams bad;
    bad.width_m = 0.0;
    EXPECT_THROW(bad.validate(), std::invalid_argument);
  }
  {
    LightBarParams bad;
    bad.close_kernel = 4;  // Must be odd.
    EXPECT_THROW(bad.validate(), std::invalid_argument);
  }
  {
    LightBarParams bad;
    bad.min_aspect_ratio = 3.0;
    bad.max_aspect_ratio = 2.0;
    EXPECT_THROW(bad.validate(), std::invalid_argument);
  }
  {
    LightBarParams bad;
    bad.default_number = "negative";
    EXPECT_THROW(bad.validate(), std::invalid_argument);
  }
}

TEST(LightBarDetector, DetectorLightBarModeDispatchesWithoutClassifier)
{
  Detector detector(DigitParams{}, EnemyColor::RED);
  detector.detector_mode = "light_bar";
  EXPECT_EQ(detector.classifier, nullptr);

  cv::Mat rgb(720, 1280, CV_8UC3, cv::Scalar(10, 10, 10));
  drawRotatedBar(rgb, {550.0f, 360.0f}, 70.0, 12.0, 0.0, cv::Scalar(245, 18, 18));
  drawRotatedBar(rgb, {730.0f, 360.0f}, 70.0, 12.0, 0.0, cv::Scalar(245, 18, 18));

  const auto armors = detector.detect(rgb);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_EQ(armors.front().number, "3");
  EXPECT_TRUE(armors.front().pose_points_valid);
  EXPECT_FALSE(detector.binary_img.empty());
  EXPECT_EQ(detector.debug_armors.filtered_candidates, 1U);
  EXPECT_TRUE(detector.numberImages().empty());
}
