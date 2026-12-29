// Copyright 2026. Licensed under the Apache License, Version 2.0.
#ifndef ARMOR_DETECTOR_LIGHT_BAR_DETECTOR_HPP_
#define ARMOR_DETECTOR_LIGHT_BAR_DETECTOR_HPP_

#include <cstdint>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "armor_detector/types.hpp"
#include "rm_interfaces/msg/debug_armors.hpp"

namespace fyt::auto_aim
{
struct LightBar
{
  cv::Point2f top{};
  cv::Point2f bottom{};
  cv::Point2f center{};
  cv::Point2f axis{};  // Unit vector pointing from bottom toward top (aligned with world +Z).
  double length = 0.0;
  double width = 0.0;
  double area = 0.0;
  double solidity = 0.0;
  double tilt_deg = 0.0;
  double mean_intensity = 0.0;
  double mean_color_diff = 0.0;
  cv::Rect bbox{};
  std::vector<cv::Point> contour;
};

struct LightBarParams
{
  // Assigned label when classification is bypassed (keeps 4-plate IMM & PnP lookup unified).
  std::string default_number = "3";

  // Physical PnP 4-point rectangle formed by the two light bars (metres).
  // Origin is the midpoint of the four endpoints (center between the two light bars).
  double width_m = 0.135;   // Horizontal spacing between left & right light-bar centerlines.
  double height_m = 0.055;  // Effective luminous length of a single light bar.

  // Color segmentation (RGB input: R=0, G=1, B=2).
  int value_min = 120;
  int color_diff_min = 35;
  bool white_core_enabled = true;
  int white_core_min = 235;
  int white_core_dilate_px = 3;
  double local_seed_ratio = 0.55;
  int local_seed_radius_px = 64;
  int close_kernel = 3;  // Odd in [1, 15].

  // Single light-bar geometric filtering.
  int min_area_px = 12;
  double min_length_px = 6.0;
  double max_length_px = 600.0;
  double min_width_ratio = 0.05;
  double max_width_ratio = 0.65;
  double max_tilt_deg = 45.0;
  double min_solidity = 0.45;
  int max_lights = 32;

  // Collinear merge for segmented LED beads inside one light bar.
  bool merge_broken_enabled = true;
  double merge_max_angle_deg = 12.0;
  double merge_max_gap_ratio = 0.65;
  double merge_max_lateral_ratio = 0.85;

  // Sub-pixel endpoint refinement along brightness-weighted PCA axis.
  bool subpixel_corners_enabled = true;
  double endpoint_gradient_min = 15.0;

  // Pair matching constraints for a 2-light-bar armor panel.
  double min_light_length_ratio = 0.50;
  double max_angle_diff_deg = 15.0;
  double max_center_angle_diff_deg = 25.0;
  double min_aspect_ratio = 0.80;  // center_dist / avg_light_length (covers 60-deg foreshortening).
  double max_aspect_ratio = 4.50;
  bool reject_contained_light = true;

  // Optional center-panel concentric-ring / texture verification (disabled by default for dark
  // 1000..2000us low-exposure frames; enable if background red/blue light pairs cause false locks).
  bool center_check_enabled = false;
  int center_min_contrast = 18;
  double center_min_radial_alignment = 0.45;

  void validate() const;
};

class LightBarDetector
{
public:
  explicit LightBarDetector(const LightBarParams & params = {});

  std::vector<Armor> detect(
    const cv::Mat & input_rgb, EnemyColor color, cv::Point2f image_up, cv::Mat & binary_out,
    rm_interfaces::msg::DebugArmors & debug_out, const cv::Rect & search_region = {}) const;

  const std::vector<LightBar> & lastLights() const noexcept { return last_lights_; }

  LightBarParams params;

private:
  cv::Mat buildMask(const cv::Mat & input_rgb, EnemyColor color, cv::Rect & active_roi) const;
  std::vector<LightBar> extractLights(
    const cv::Mat & input_rgb, const cv::Mat & mask, const cv::Rect & active_roi,
    cv::Point roi_offset, EnemyColor color, cv::Point2f v_up) const;
  std::vector<LightBar> mergeBrokenLights(std::vector<LightBar> lights, cv::Point2f v_up) const;
  void refineEndpointsSubpixel(
    const cv::Mat & input_rgb, EnemyColor color, std::vector<LightBar> & lights) const;
  bool passesCenterRingCheck(
    const cv::Mat & input_rgb, const std::array<cv::Point2f, 4> & corners) const;

  mutable std::vector<LightBar> last_lights_;
};
}  // namespace fyt::auto_aim

#endif  // ARMOR_DETECTOR_LIGHT_BAR_DETECTOR_HPP_
