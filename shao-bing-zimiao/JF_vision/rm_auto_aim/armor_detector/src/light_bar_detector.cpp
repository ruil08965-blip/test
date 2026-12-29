// Copyright 2026. Licensed under the Apache License, Version 2.0.
#include "armor_detector/light_bar_detector.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utility>

namespace fyt::auto_aim
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

cv::Point2f normalizeUp(cv::Point2f up) noexcept
{
  const double norm = std::hypot(static_cast<double>(up.x), static_cast<double>(up.y));
  if (!std::isfinite(norm) || norm < 0.2) {
    return {0.0f, -1.0f};
  }
  return {static_cast<float>(up.x / norm), static_cast<float>(up.y / norm)};
}

// Color-selective response that suppresses white target panels and dark backgrounds alike while
// staying bright on emissive red/blue light bars.
float sampleChromaResponse(
  const cv::Mat & rgb, float x, float y, int selected, int opposite) noexcept
{
  if (
    x < 0.0f || y < 0.0f || x > static_cast<float>(rgb.cols - 1) ||
    y > static_cast<float>(rgb.rows - 1)) {
    return 0.0f;
  }
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = std::min(x0 + 1, rgb.cols - 1);
  const int y1 = std::min(y0 + 1, rgb.rows - 1);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);

  auto eval = [&](int px, int py) -> float {
    const uint8_t * p = rgb.ptr<uint8_t>(py) + 3 * px;
    const float sel = static_cast<float>(p[selected]);
    const float other = static_cast<float>(std::max(p[1], p[opposite]));
    return std::max(0.0f, sel - 0.85f * other);
  };

  const float v00 = eval(x0, y0);
  const float v10 = eval(x1, y0);
  const float v01 = eval(x0, y1);
  const float v11 = eval(x1, y1);
  const float top = v00 + fx * (v10 - v00);
  const float bot = v01 + fx * (v11 - v01);
  return top + fy * (bot - top);
}

bool computeWeightedAxis(
  const std::vector<cv::Point> & contour, const cv::Rect & bbox, const cv::Mat & rgb, int selected,
  int opposite, cv::Point2f v_up, cv::Point2f & center_out, cv::Point2f & axis_out,
  double & t_min_out, double & t_max_out, double & half_width_out)
{
  if (contour.size() < 4U || bbox.width <= 0 || bbox.height <= 0) return false;
  const cv::Rect clipped = bbox & cv::Rect(0, 0, rgb.cols, rgb.rows);
  if (clipped.empty()) return false;

  // Rasterize only this contour's tiny bounding box so PCA weights interior luminous LED core
  // pixels rather than dim perimeter halo/reflection pixels.
  cv::Mat local_mask(clipped.height, clipped.width, CV_8UC1, cv::Scalar(0));
  const std::vector<std::vector<cv::Point>> single{contour};
  cv::drawContours(
    local_mask, single, 0, cv::Scalar(255), cv::FILLED, cv::LINE_8, cv::noArray(), INT_MAX,
    -clipped.tl());

  auto pixelWeight = [&](int x, int y) -> double {
    const uint8_t * p = rgb.ptr<uint8_t>(y) + 3 * x;
    const double sel = static_cast<double>(p[selected]);
    const double g = static_cast<double>(p[1]);
    const double opp = static_cast<double>(p[opposite]);
    const double other = std::max(g, opp);
    double w_lin = std::max(0.0, sel - 0.5 * other);
    if (sel >= 235.0 && std::min(g, opp) >= 140.0) {
      w_lin = std::max(w_lin, 240.0);
    }
    const double excess = std::max(1.0, w_lin - 70.0);
    return excess * excess;
  };

  double w_sum = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  for (int ly = 0; ly < clipped.height; ++ly) {
    const uint8_t * mrow = local_mask.ptr<uint8_t>(ly);
    const int y = clipped.y + ly;
    for (int lx = 0; lx < clipped.width; ++lx) {
      if (!mrow[lx]) continue;
      const int x = clipped.x + lx;
      const double w = pixelWeight(x, y);
      w_sum += w;
      cx += w * static_cast<double>(x);
      cy += w * static_cast<double>(y);
    }
  }
  if (w_sum <= 1e-6) return false;
  cx /= w_sum;
  cy /= w_sum;

  double sxx = 0.0;
  double syy = 0.0;
  double sxy = 0.0;
  for (int ly = 0; ly < clipped.height; ++ly) {
    const uint8_t * mrow = local_mask.ptr<uint8_t>(ly);
    const int y = clipped.y + ly;
    for (int lx = 0; lx < clipped.width; ++lx) {
      if (!mrow[lx]) continue;
      const int x = clipped.x + lx;
      const double w = pixelWeight(x, y);
      const double dx = static_cast<double>(x) - cx;
      const double dy = static_cast<double>(y) - cy;
      sxx += w * dx * dx;
      syy += w * dy * dy;
      sxy += w * dx * dy;
    }
  }

  const double theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
  cv::Point2f axis(static_cast<float>(std::cos(theta)), static_cast<float>(std::sin(theta)));
  if (axis.x * v_up.x + axis.y * v_up.y < 0.0f) {
    axis = -axis;
  }
  const cv::Point2f normal(-axis.y, axis.x);

  // Measure lateral spread around the bright weighted centroid; keep centerline locked on (cx, cy)
  // in the normal direction so one-sided tape/floor reflections cannot pull the bar sideways.
  const double var_n = std::max(
    0.25,
    (normal.x * normal.x * sxx + 2.0 * normal.x * normal.y * sxy + normal.y * normal.y * syy) /
      w_sum);
  const double sigma_n = std::sqrt(var_n);
  const double core_band = std::max(3.0, 2.5 * sigma_n);

  double t_min = std::numeric_limits<double>::infinity();
  double t_max = -std::numeric_limits<double>::infinity();
  double n_min = std::numeric_limits<double>::infinity();
  double n_max = -std::numeric_limits<double>::infinity();
  double t_min_all = std::numeric_limits<double>::infinity();
  double t_max_all = -std::numeric_limits<double>::infinity();
  for (const auto & pt : contour) {
    const double dx = static_cast<double>(pt.x) - cx;
    const double dy = static_cast<double>(pt.y) - cy;
    const double t = dx * axis.x + dy * axis.y;
    const double n = dx * normal.x + dy * normal.y;
    t_min_all = std::min(t_min_all, t);
    t_max_all = std::max(t_max_all, t);
    n_min = std::min(n_min, n);
    n_max = std::max(n_max, n);
    if (std::abs(n) <= core_band) {
      t_min = std::min(t_min, t);
      t_max = std::max(t_max, t);
    }
  }
  if (!std::isfinite(t_min) || !std::isfinite(t_max) || t_max - t_min < 1.0) {
    t_min = t_min_all;
    t_max = t_max_all;
  }
  if (!std::isfinite(t_min) || !std::isfinite(t_max) || t_max - t_min < 1.0) return false;

  const double t_mid = 0.5 * (t_min + t_max);
  center_out = {static_cast<float>(cx + t_mid * axis.x), static_cast<float>(cy + t_mid * axis.y)};
  axis_out = axis;
  t_min_out = t_min - t_mid;
  t_max_out = t_max - t_mid;
  // Use core lateral extent capped by full contour extent so side glare does not inflate width.
  half_width_out = std::max(0.5, std::min(0.5 * (n_max - n_min), 2.2 * sigma_n));
  return true;
}

double pointSegmentDistance(
  const cv::Point2f & pt, const cv::Point2f & a, const cv::Point2f & b) noexcept
{
  const cv::Point2f ab = b - a;
  const double len2 = static_cast<double>(ab.x) * ab.x + static_cast<double>(ab.y) * ab.y;
  if (len2 <= 1e-9) return cv::norm(pt - a);
  const double t = std::clamp(
    (static_cast<double>(pt.x - a.x) * ab.x + static_cast<double>(pt.y - a.y) * ab.y) / len2, 0.0,
    1.0);
  const cv::Point2f proj = a + static_cast<float>(t) * ab;
  return cv::norm(pt - proj);
}
}  // namespace

void LightBarParams::validate() const
{
  if (default_number.empty() || default_number == "negative" || default_number == "base") {
    throw std::invalid_argument("light_bar.default_number must be a valid armor id");
  }
  for (const double value :
       {width_m, height_m, min_length_px, max_length_px, min_width_ratio, max_width_ratio,
        max_tilt_deg, min_light_length_ratio, max_angle_diff_deg, max_center_angle_diff_deg,
        min_aspect_ratio, max_aspect_ratio}) {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument("Light-bar geometry/pair thresholds must be finite and positive");
    }
  }
  if (
    value_min < 0 || value_min > 255 || color_diff_min < 0 || color_diff_min > 255 ||
    white_core_min < 0 || white_core_min > 255 || white_core_dilate_px < 0 ||
    white_core_dilate_px > 16 || !std::isfinite(local_seed_ratio) || local_seed_ratio < 0.0 ||
    local_seed_ratio > 1.0 || local_seed_radius_px < 8 || local_seed_radius_px > 512 ||
    close_kernel < 1 || close_kernel > 15 || close_kernel % 2 == 0) {
    throw std::invalid_argument("Invalid light-bar color segmentation parameters");
  }
  if (
    min_area_px < 4 || min_length_px >= max_length_px || min_width_ratio >= max_width_ratio ||
    max_tilt_deg > 85.0 || !std::isfinite(min_solidity) || min_solidity < 0.0 ||
    min_solidity > 1.0 || max_lights < 2 || max_lights > 128) {
    throw std::invalid_argument("Invalid light-bar single-bar filter parameters");
  }
  if (
    !std::isfinite(merge_max_angle_deg) || merge_max_angle_deg <= 0.0 ||
    !std::isfinite(merge_max_gap_ratio) || merge_max_gap_ratio <= 0.0 ||
    !std::isfinite(merge_max_lateral_ratio) || merge_max_lateral_ratio <= 0.0 ||
    !std::isfinite(endpoint_gradient_min) || endpoint_gradient_min < 0.0 ||
    min_light_length_ratio > 1.0 || min_aspect_ratio >= max_aspect_ratio ||
    center_min_contrast < 0 || center_min_contrast > 255 ||
    !std::isfinite(center_min_radial_alignment) || center_min_radial_alignment < 0.0 ||
    center_min_radial_alignment > 1.0) {
    throw std::invalid_argument("Invalid light-bar merge/pair/center-check parameters");
  }
}

LightBarDetector::LightBarDetector(const LightBarParams & p) : params(p) { params.validate(); }

cv::Mat LightBarDetector::buildMask(
  const cv::Mat & input_rgb, EnemyColor color, cv::Rect & active_roi) const
{
  active_roi = {};
  if (input_rgb.empty() || input_rgb.type() != CV_8UC3) return {};

  const int rows = input_rgb.rows;
  const int cols = input_rgb.cols;
  const int selected = color == EnemyColor::RED ? 0 : 2;
  const int opposite = selected == 0 ? 2 : 0;
  const int value_min = params.value_min;
  const int diff_min = params.color_diff_min;
  const bool use_white_core = params.white_core_enabled;
  const int white_min = params.white_core_min;

  cv::Mat mask(rows, cols, CV_8UC1, cv::Scalar(0));
  cv::Mat white_cores;
  if (use_white_core) {
    white_cores = cv::Mat(rows, cols, CV_8UC1, cv::Scalar(0));
  }

  int min_x = cols, max_x = -1, min_y = rows, max_y = -1;
  bool any_white = false;
  for (int y = 0; y < rows; ++y) {
    const uint8_t * src = input_rgb.ptr<uint8_t>(y);
    uint8_t * dst = mask.ptr<uint8_t>(y);
    uint8_t * wdst = use_white_core ? white_cores.ptr<uint8_t>(y) : nullptr;
    int row_min_x = cols;
    int row_max_x = -1;
    for (int x = 0; x < cols; ++x) {
      const uint8_t sel = src[3 * x + selected];
      const uint8_t g = src[3 * x + 1];
      const uint8_t opp = src[3 * x + opposite];
      const uint8_t other = std::max(g, opp);
      if (sel >= value_min && static_cast<int>(sel) - static_cast<int>(other) >= diff_min) {
        dst[x] = 255;
        if (x < row_min_x) row_min_x = x;
        row_max_x = x;
      } else if (use_white_core && sel >= white_min && sel >= other && std::min(g, opp) >= 140) {
        wdst[x] = 255;
        any_white = true;
      }
    }
    if (row_max_x >= 0) {
      if (y < min_y) min_y = y;
      max_y = y;
      if (row_min_x < min_x) min_x = row_min_x;
      if (row_max_x > max_x) max_x = row_max_x;
    }
  }

  if (max_x < 0) {
    return mask;
  }

  const int pad = std::max({params.close_kernel / 2 + 4, params.white_core_dilate_px + 4, 8});
  const int roi_x0 = std::max(0, min_x - pad);
  const int roi_y0 = std::max(0, min_y - pad);
  const int roi_x1 = std::min(cols, max_x + 1 + pad);
  const int roi_y1 = std::min(rows, max_y + 1 + pad);
  active_roi = cv::Rect(roi_x0, roi_y0, roi_x1 - roi_x0, roi_y1 - roi_y0);

  cv::Mat mask_roi = mask(active_roi);

  // Local peak pruning: strips weak red/blue spill reflections on tape/cardboard near bright LEDs.
  if (params.local_seed_ratio > 0.0) {
    const int rw = active_roi.width;
    const int rh = active_roi.height;
    constexpr int kCell = 8;
    const int gw = (rw + kCell - 1) / kCell;
    const int gh = (rh + kCell - 1) / kCell;
    cv::Mat grid(gh, gw, CV_8UC1, cv::Scalar(0));
    for (int y = 0; y < rh; ++y) {
      const uint8_t * src = input_rgb.ptr<uint8_t>(roi_y0 + y) + 3 * roi_x0;
      const uint8_t * mrow = mask_roi.ptr<uint8_t>(y);
      uint8_t * grow = grid.ptr<uint8_t>(y / kCell);
      for (int x = 0; x < rw; ++x) {
        if (!mrow[x]) continue;
        const int diff = static_cast<int>(src[3 * x + selected]) -
                         static_cast<int>(std::max(src[3 * x + 1], src[3 * x + opposite]));
        const uint8_t val = static_cast<uint8_t>(std::clamp(diff, 0, 255));
        uint8_t & cell = grow[x / kCell];
        if (val > cell) cell = val;
      }
    }
    const int radius_cells = std::max(1, (params.local_seed_radius_px + kCell - 1) / kCell);
    const int dilate_size = 2 * radius_cells + 1;
    cv::Mat local_peaks;
    cv::dilate(
      grid, local_peaks, cv::getStructuringElement(cv::MORPH_RECT, {dilate_size, dilate_size}));
    cv::Mat strong_cores(rh, rw, CV_8UC1, cv::Scalar(0));
    for (int y = 0; y < rh; ++y) {
      const uint8_t * src = input_rgb.ptr<uint8_t>(roi_y0 + y) + 3 * roi_x0;
      const uint8_t * mrow = mask_roi.ptr<uint8_t>(y);
      const uint8_t * prow = local_peaks.ptr<uint8_t>(y / kCell);
      uint8_t * srow = strong_cores.ptr<uint8_t>(y);
      for (int x = 0; x < rw; ++x) {
        if (!mrow[x]) continue;
        const int diff = static_cast<int>(src[3 * x + selected]) -
                         static_cast<int>(std::max(src[3 * x + 1], src[3 * x + opposite]));
        const int seed_thres = std::max(
          diff_min, static_cast<int>(std::ceil(prow[x / kCell] * params.local_seed_ratio)));
        if (diff >= seed_thres) srow[x] = 255;
      }
    }
    static const cv::Mat support_kernel = cv::Mat::ones(5, 5, CV_8U);
    cv::Mat support;
    cv::dilate(strong_cores, support, support_kernel);
    cv::bitwise_and(mask_roi, support, mask_roi);
  }

  // Re-attach overexposed white LED bead cores strictly adjacent to verified colored halo pixels.
  if (use_white_core && any_white && params.white_core_dilate_px > 0) {
    const int k = 2 * params.white_core_dilate_px + 1;
    cv::Mat halo;
    cv::dilate(mask_roi, halo, cv::getStructuringElement(cv::MORPH_ELLIPSE, {k, k}));
    cv::Mat attached;
    cv::bitwise_and(white_cores(active_roi), halo, attached);
    cv::bitwise_or(mask_roi, attached, mask_roi);
  }

  if (params.close_kernel > 1) {
    const cv::Mat close_k =
      cv::getStructuringElement(cv::MORPH_ELLIPSE, {params.close_kernel, params.close_kernel});
    cv::morphologyEx(mask_roi, mask_roi, cv::MORPH_CLOSE, close_k);
  }

  return mask;
}

std::vector<LightBar> LightBarDetector::extractLights(
  const cv::Mat & input_rgb, const cv::Mat & mask, const cv::Rect & active_roi,
  cv::Point roi_offset, EnemyColor color, cv::Point2f v_up) const
{
  std::vector<LightBar> lights;
  if (active_roi.empty()) return lights;

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(
    mask(active_roi), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE,
    active_roi.tl() + roi_offset);

  const int selected = color == EnemyColor::RED ? 0 : 2;
  const int opposite = selected == 0 ? 2 : 0;

  for (auto & contour : contours) {
    if (contour.size() < 4U) continue;
    const double area = cv::contourArea(contour);
    if (!std::isfinite(area) || area < static_cast<double>(params.min_area_px)) continue;

    const cv::Rect bbox = cv::boundingRect(contour);
    cv::Point2f center{}, axis{};
    double t_min = 0.0, t_max = 0.0, half_width = 0.0;
    if (!computeWeightedAxis(
          contour, bbox, input_rgb, selected, opposite, v_up, center, axis, t_min, t_max,
          half_width)) {
      continue;
    }

    const double length = t_max - t_min;
    const double width = 2.0 * half_width;
    if (
      !std::isfinite(length) || !std::isfinite(width) || length < params.min_length_px ||
      length > params.max_length_px) {
      continue;
    }

    const double width_ratio = width / length;
    if (width_ratio < params.min_width_ratio || width_ratio > params.max_width_ratio) continue;

    const double cos_tilt =
      std::clamp(static_cast<double>(axis.x * v_up.x + axis.y * v_up.y), -1.0, 1.0);
    const double tilt_deg = std::acos(std::abs(cos_tilt)) * kRadToDeg;
    if (!std::isfinite(tilt_deg) || tilt_deg > params.max_tilt_deg) continue;

    const double box_area = std::max(1.0, length * width);
    const double solidity = area / box_area;
    if (!std::isfinite(solidity) || solidity < params.min_solidity) continue;

    double sum_sel = 0.0;
    double sum_diff = 0.0;
    size_t samples = 0;
    for (const auto & pt : contour) {
      if (pt.x < 0 || pt.x >= input_rgb.cols || pt.y < 0 || pt.y >= input_rgb.rows) continue;
      const uint8_t * p = input_rgb.ptr<uint8_t>(pt.y) + 3 * pt.x;
      const int sel = p[selected];
      const int other = std::max(p[1], p[opposite]);
      sum_sel += static_cast<double>(sel);
      sum_diff += static_cast<double>(sel - other);
      ++samples;
    }
    if (samples == 0U) continue;

    LightBar bar;
    bar.center = center;
    bar.axis = axis;
    bar.top = center + static_cast<float>(t_max) * axis;
    bar.bottom = center + static_cast<float>(t_min) * axis;
    bar.length = length;
    bar.width = width;
    bar.area = area;
    bar.solidity = solidity;
    bar.tilt_deg = tilt_deg;
    bar.mean_intensity = sum_sel / static_cast<double>(samples);
    bar.mean_color_diff = sum_diff / static_cast<double>(samples);
    bar.bbox = bbox;
    bar.contour = std::move(contour);
    lights.push_back(std::move(bar));
  }

  if (lights.size() > static_cast<size_t>(params.max_lights)) {
    std::partial_sort(
      lights.begin(), lights.begin() + params.max_lights, lights.end(),
      [](const LightBar & a, const LightBar & b) { return a.area > b.area; });
    lights.resize(static_cast<size_t>(params.max_lights));
  }
  return lights;
}

std::vector<LightBar> LightBarDetector::mergeBrokenLights(
  std::vector<LightBar> lights, cv::Point2f v_up) const
{
  if (!params.merge_broken_enabled || lights.size() < 2U) return lights;

  bool merged_any = true;
  while (merged_any && lights.size() >= 2U) {
    merged_any = false;
    for (size_t i = 0; i < lights.size() && !merged_any; ++i) {
      for (size_t j = i + 1; j < lights.size(); ++j) {
        const auto & a = lights[i];
        const auto & b = lights[j];
        const double cos_ang =
          std::clamp(static_cast<double>(a.axis.x * b.axis.x + a.axis.y * b.axis.y), -1.0, 1.0);
        const double angle_deg = std::acos(std::abs(cos_ang)) * kRadToDeg;
        if (angle_deg > params.merge_max_angle_deg) continue;

        cv::Point2f avg_axis = a.axis + b.axis;
        const double norm = std::hypot(avg_axis.x, avg_axis.y);
        if (norm < 1e-4) continue;
        avg_axis *= static_cast<float>(1.0 / norm);
        if (avg_axis.x * v_up.x + avg_axis.y * v_up.y < 0.0f) avg_axis = -avg_axis;
        const cv::Point2f normal(-avg_axis.y, avg_axis.x);

        const cv::Point2f delta = b.center - a.center;
        const double lateral = std::abs(delta.x * normal.x + delta.y * normal.y);
        const double avg_width = 0.5 * (a.width + b.width);
        if (lateral > params.merge_max_lateral_ratio * std::max(avg_width, 3.0)) continue;

        const double a_t0 = a.bottom.x * avg_axis.x + a.bottom.y * avg_axis.y;
        const double a_t1 = a.top.x * avg_axis.x + a.top.y * avg_axis.y;
        const double b_t0 = b.bottom.x * avg_axis.x + b.bottom.y * avg_axis.y;
        const double b_t1 = b.top.x * avg_axis.x + b.top.y * avg_axis.y;
        const double a_min = std::min(a_t0, a_t1);
        const double a_max = std::max(a_t0, a_t1);
        const double b_min = std::min(b_t0, b_t1);
        const double b_max = std::max(b_t0, b_t1);
        const double gap = std::max(b_min - a_max, a_min - b_max);
        const double ref_len = std::max(a.length, b.length);
        if (
          gap < -0.25 * std::min(a.length, b.length) ||
          gap > params.merge_max_gap_ratio * ref_len) {
          continue;
        }

        // Combine contours and recompute endpoints cleanly.
        LightBar combined = a;
        combined.contour.insert(combined.contour.end(), b.contour.begin(), b.contour.end());
        const double new_min = std::min(a_min, b_min);
        const double new_max = std::max(a_max, b_max);
        const double new_len = new_max - new_min;
        if (new_len > params.max_length_px) continue;
        const double new_width = std::max(a.width, b.width);
        if (new_width / new_len > params.max_width_ratio) continue;

        const cv::Point2f base_center = static_cast<float>(a.area / (a.area + b.area)) * a.center +
                                        static_cast<float>(b.area / (a.area + b.area)) * b.center;
        const double c_proj = base_center.x * avg_axis.x + base_center.y * avg_axis.y;
        combined.axis = avg_axis;
        combined.top = base_center + static_cast<float>(new_max - c_proj) * avg_axis;
        combined.bottom = base_center + static_cast<float>(new_min - c_proj) * avg_axis;
        combined.center = 0.5f * (combined.top + combined.bottom);
        combined.length = new_len;
        combined.width = new_width;
        combined.area = a.area + b.area;
        combined.solidity = combined.area / std::max(1.0, combined.length * combined.width);
        combined.mean_intensity =
          (a.mean_intensity * a.area + b.mean_intensity * b.area) / combined.area;
        combined.mean_color_diff =
          (a.mean_color_diff * a.area + b.mean_color_diff * b.area) / combined.area;
        combined.bbox = a.bbox | b.bbox;
        const double cos_tilt =
          std::clamp(static_cast<double>(avg_axis.x * v_up.x + avg_axis.y * v_up.y), -1.0, 1.0);
        combined.tilt_deg = std::acos(std::abs(cos_tilt)) * kRadToDeg;

        lights[i] = std::move(combined);
        lights.erase(lights.begin() + static_cast<ptrdiff_t>(j));
        merged_any = true;
        break;
      }
    }
  }
  return lights;
}

void LightBarDetector::refineEndpointsSubpixel(
  const cv::Mat & input_rgb, EnemyColor color, std::vector<LightBar> & lights) const
{
  if (!params.subpixel_corners_enabled) return;

  const int selected = color == EnemyColor::RED ? 0 : 2;
  const int opposite = selected == 0 ? 2 : 0;

  for (auto & bar : lights) {
    if (bar.length < 4.0) continue;
    const cv::Point2f normal(-bar.axis.y, bar.axis.x);
    const float half_scan_w = static_cast<float>(std::min(bar.width * 0.25, 3.0));
    const std::array<float, 3> lateral_offsets = {-half_scan_w, 0.0f, half_scan_w};

    auto refineOneEnd = [&](double sign) -> cv::Point2f {
      const double half_len = 0.5 * bar.length;
      const double s_start = std::max(0.0, half_len * 0.65);
      const double s_end = half_len + std::clamp(half_len * 0.35, 2.0, 8.0);
      constexpr double kStep = 0.5;
      const int n_steps = static_cast<int>(std::floor((s_end - s_start) / kStep)) + 1;
      if (n_steps < 5) {
        return sign > 0.0 ? bar.top : bar.bottom;
      }

      std::vector<double> profile(static_cast<size_t>(n_steps), 0.0);
      for (int k = 0; k < n_steps; ++k) {
        const double s = s_start + static_cast<double>(k) * kStep;
        double sum = 0.0;
        for (const float lat : lateral_offsets) {
          const cv::Point2f pt =
            bar.center + static_cast<float>(sign * s) * bar.axis + lat * normal;
          sum +=
            static_cast<double>(sampleChromaResponse(input_rgb, pt.x, pt.y, selected, opposite));
        }
        profile[static_cast<size_t>(k)] = sum / static_cast<double>(lateral_offsets.size());
      }

      // Locate steepest outward intensity drop and refine via 3-point parabolic fit.
      int best_idx = -1;
      double best_grad = params.endpoint_gradient_min;
      for (int k = 1; k + 1 < n_steps; ++k) {
        const double grad =
          0.5 * (profile[static_cast<size_t>(k - 1)] - profile[static_cast<size_t>(k + 1)]);
        if (grad > best_grad) {
          best_grad = grad;
          best_idx = k;
        }
      }
      if (best_idx < 0) {
        return sign > 0.0 ? bar.top : bar.bottom;
      }

      double refined_k = static_cast<double>(best_idx);
      if (best_idx >= 2 && best_idx + 2 < n_steps) {
        const double g_prev = 0.5 * (profile[static_cast<size_t>(best_idx - 2)] -
                                     profile[static_cast<size_t>(best_idx)]);
        const double g_curr = best_grad;
        const double g_next = 0.5 * (profile[static_cast<size_t>(best_idx)] -
                                     profile[static_cast<size_t>(best_idx + 2)]);
        const double denom = 2.0 * (g_prev - 2.0 * g_curr + g_next);
        if (std::abs(denom) > 1e-6) {
          const double delta = std::clamp((g_prev - g_next) / denom, -0.5, 0.5);
          refined_k += delta;
        }
      }
      const double refined_s = s_start + refined_k * kStep;
      // Guard against excessive drift from geometric contour endpoint.
      const double max_shift = std::clamp(0.25 * bar.length, 2.0, 6.0);
      const double clamped_s = std::clamp(refined_s, half_len - max_shift, half_len + max_shift);
      return bar.center + static_cast<float>(sign * clamped_s) * bar.axis;
    };

    const cv::Point2f refined_top = refineOneEnd(+1.0);
    const cv::Point2f refined_bottom = refineOneEnd(-1.0);
    const double refined_len = cv::norm(refined_top - refined_bottom);
    if (std::isfinite(refined_len) && refined_len >= params.min_length_px * 0.8) {
      bar.top = refined_top;
      bar.bottom = refined_bottom;
      bar.center = 0.5f * (bar.top + bar.bottom);
      bar.length = refined_len;
    }
  }
}

bool LightBarDetector::passesCenterRingCheck(
  const cv::Mat & input_rgb, const std::array<cv::Point2f, 4> & corners) const
{
  if (!params.center_check_enabled) return true;

  // Warp the interior square between the two light bars to a 40x40 grayscale patch.
  // Order: corners = {BL, TL, TR, BR}. Extend vertically slightly around light-bar endpoints
  // so the inner concentric rings are captured even when light bars are shorter than the board.
  const cv::Point2f left_mid = 0.5f * (corners[0] + corners[1]);
  const cv::Point2f right_mid = 0.5f * (corners[2] + corners[3]);
  const cv::Point2f left_up = corners[1] - corners[0];
  const cv::Point2f right_up = corners[2] - corners[3];
  const float inset = 0.14f;
  const float v_scale = 0.75f;
  const cv::Point2f span = right_mid - left_mid;
  const cv::Point2f p_bl = left_mid + inset * span - v_scale * left_up;
  const cv::Point2f p_tl = left_mid + inset * span + v_scale * left_up;
  const cv::Point2f p_tr = right_mid - inset * span + v_scale * right_up;
  const cv::Point2f p_br = right_mid - inset * span - v_scale * right_up;

  constexpr int kSize = 40;
  const std::array<cv::Point2f, 4> src_pts = {p_bl, p_tl, p_tr, p_br};
  const std::array<cv::Point2f, 4> dst_pts = {
    cv::Point2f(0.0f, kSize - 1.0f), cv::Point2f(0.0f, 0.0f), cv::Point2f(kSize - 1.0f, 0.0f),
    cv::Point2f(kSize - 1.0f, kSize - 1.0f)};
  const cv::Mat H = cv::getPerspectiveTransform(src_pts.data(), dst_pts.data());
  if (H.empty()) return true;

  cv::Mat patch_rgb, patch_gray;
  cv::warpPerspective(
    input_rgb, patch_rgb, H, {kSize, kSize}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  cv::cvtColor(patch_rgb, patch_gray, cv::COLOR_RGB2GRAY);

  // Check robust contrast (P90 - P10) to reject uniform dark/white backgrounds.
  std::array<uint8_t, kSize * kSize> vals{};
  std::copy(patch_gray.datastart, patch_gray.dataend, vals.begin());
  const size_t p10_idx = vals.size() / 10U;
  const size_t p90_idx = (vals.size() * 9U) / 10U;
  std::nth_element(vals.begin(), vals.begin() + p10_idx, vals.end());
  const int p10 = vals[p10_idx];
  std::nth_element(vals.begin(), vals.begin() + p90_idx, vals.end());
  const int p90 = vals[p90_idx];
  if (p90 - p10 < params.center_min_contrast) {
    return false;
  }

  // Concentric rings have image gradients strongly aligned with radial vectors from the center.
  cv::Mat gx, gy;
  cv::Sobel(patch_gray, gx, CV_32F, 1, 0, 3);
  cv::Sobel(patch_gray, gy, CV_32F, 0, 1, 3);
  const float center = 0.5f * static_cast<float>(kSize - 1);
  double radial_dot_sum = 0.0;
  double mag_sum = 0.0;
  for (int y = 4; y < kSize - 4; ++y) {
    const float * rx = gx.ptr<float>(y);
    const float * ry = gy.ptr<float>(y);
    for (int x = 4; x < kSize - 4; ++x) {
      const float dx = static_cast<float>(x) - center;
      const float dy = static_cast<float>(y) - center;
      const float r = std::hypot(dx, dy);
      if (r < 4.0f || r > 16.0f) continue;
      const float mag = std::hypot(rx[x], ry[x]);
      if (mag < 12.0f) continue;
      const float align = std::abs((rx[x] * dx + ry[x] * dy) / (mag * r));
      radial_dot_sum += static_cast<double>(align * mag);
      mag_sum += static_cast<double>(mag);
    }
  }
  if (mag_sum <= 1e-3) return false;
  return (radial_dot_sum / mag_sum) >= params.center_min_radial_alignment;
}

std::vector<Armor> LightBarDetector::detect(
  const cv::Mat & input_rgb, EnemyColor color, cv::Point2f image_up, cv::Mat & binary_out,
  rm_interfaces::msg::DebugArmors & debug_out, const cv::Rect & search_region) const
{
  std::vector<Armor> armors;
  last_lights_.clear();
  debug_out = rm_interfaces::msg::DebugArmors{};
  binary_out.release();

  if (input_rgb.empty() || input_rgb.type() != CV_8UC3) return armors;

  const cv::Rect full_frame(0, 0, input_rgb.cols, input_rgb.rows);
  const cv::Rect region = search_region.empty() ? full_frame : (search_region & full_frame);
  if (region.empty()) return armors;

  const cv::Point2f v_up = normalizeUp(image_up);
  const cv::Point2f u_right(-v_up.y, v_up.x);

  cv::Rect active_roi;
  const cv::Mat mask = buildMask(input_rgb(region), color, active_roi);
  if (mask.empty()) return armors;

  if (region == full_frame) {
    binary_out = mask;
  } else {
    binary_out = cv::Mat::zeros(input_rgb.size(), CV_8UC1);
    mask.copyTo(binary_out(region));
  }
  if (active_roi.empty()) return armors;

  auto lights = extractLights(input_rgb, mask, active_roi, region.tl(), color, v_up);
  lights = mergeBrokenLights(std::move(lights), v_up);
  refineEndpointsSubpixel(input_rgb, color, lights);

  // Sort along world-right direction for deterministic left->right pairing.
  std::sort(lights.begin(), lights.end(), [&](const LightBar & a, const LightBar & b) {
    const double pa = a.center.x * u_right.x + a.center.y * u_right.y;
    const double pb = b.center.x * u_right.x + b.center.y * u_right.y;
    return pa < pb;
  });

  last_lights_ = lights;
  debug_out.foreground_components = static_cast<uint32_t>(lights.size());
  if (lights.size() < 2U) return armors;

  const double nominal_aspect = params.width_m / params.height_m;

  struct PairCandidate
  {
    size_t left_idx = 0;
    size_t right_idx = 0;
    double score = 0.0;
    double aspect_ratio = 0.0;
    std::array<cv::Point2f, 4> corners{};
    cv::Point2f center{};
  };

  std::vector<PairCandidate> candidates;
  for (size_t i = 0; i < lights.size(); ++i) {
    for (size_t j = i + 1; j < lights.size(); ++j) {
      const auto & l_bar = lights[i];
      const auto & r_bar = lights[j];

      const double min_len = std::min(l_bar.length, r_bar.length);
      const double max_len = std::max(l_bar.length, r_bar.length);
      const double len_ratio = max_len > 1e-6 ? (min_len / max_len) : 0.0;
      if (len_ratio < params.min_light_length_ratio) continue;

      const double cos_par = std::clamp(
        static_cast<double>(l_bar.axis.x * r_bar.axis.x + l_bar.axis.y * r_bar.axis.y), -1.0, 1.0);
      const double angle_diff_deg = std::acos(std::abs(cos_par)) * kRadToDeg;
      if (angle_diff_deg > params.max_angle_diff_deg) continue;

      const cv::Point2f center_vec = r_bar.center - l_bar.center;
      const double center_dist = std::hypot(center_vec.x, center_vec.y);
      const double avg_len = 0.5 * (l_bar.length + r_bar.length);
      if (avg_len <= 1e-6 || center_dist <= 1e-6) continue;

      const double aspect = center_dist / avg_len;
      if (aspect < params.min_aspect_ratio || aspect > params.max_aspect_ratio) continue;

      // Centerline between left & right bars should be approximately orthogonal to average bar
      // axis.
      cv::Point2f avg_axis = l_bar.axis + r_bar.axis;
      const double axis_norm = std::hypot(avg_axis.x, avg_axis.y);
      if (axis_norm < 1e-4) continue;
      avg_axis *= static_cast<float>(1.0 / axis_norm);
      const double cos_ortho = std::clamp(
        std::abs((center_vec.x * avg_axis.x + center_vec.y * avg_axis.y) / center_dist), 0.0, 1.0);
      const double center_angle_err_deg = std::asin(cos_ortho) * kRadToDeg;
      if (center_angle_err_deg > params.max_center_angle_diff_deg) continue;

      // Ensure no third comparable light bar lies strictly between this pair (prevents cross-plate
      // false pairing when two adjacent faces of a 4-plate robot are visible simultaneously).
      if (params.reject_contained_light) {
        bool contained = false;
        const double l_proj = l_bar.center.x * u_right.x + l_bar.center.y * u_right.y;
        const double r_proj = r_bar.center.x * u_right.x + r_bar.center.y * u_right.y;
        for (size_t k = i + 1; k < j; ++k) {
          const auto & mid = lights[k];
          if (mid.length < 0.45 * avg_len) continue;
          const double m_proj = mid.center.x * u_right.x + mid.center.y * u_right.y;
          if (m_proj <= l_proj + 1.0 || m_proj >= r_proj - 1.0) continue;
          if (pointSegmentDistance(mid.center, l_bar.center, r_bar.center) < 0.65 * avg_len) {
            contained = true;
            break;
          }
        }
        if (contained) continue;
      }

      // Semantic order: P0=BL, P1=TL, P2=TR, P3=BR.
      const std::array<cv::Point2f, 4> corners = {l_bar.bottom, l_bar.top, r_bar.top, r_bar.bottom};
      const std::vector<cv::Point2f> quad(corners.begin(), corners.end());
      const double quad_area = cv::contourArea(quad, true);
      if (!cv::isContourConvex(quad) || !std::isfinite(quad_area) || quad_area <= 1.0) continue;

      if (!passesCenterRingCheck(input_rgb, corners)) continue;

      // Composite quality score in (0, 1]: rewards parallel, equal-length, orthogonal, well-formed
      // pairs whose aspect lies near the foreshortened physical plate range.
      const double parallel_score = std::max(0.0, 1.0 - angle_diff_deg / params.max_angle_diff_deg);
      const double ortho_score =
        std::max(0.0, 1.0 - center_angle_err_deg / params.max_center_angle_diff_deg);
      const double length_score = std::clamp(len_ratio, 0.0, 1.0);
      // Nominal foreshortened aspect is <= nominal_aspect; penalize exceeding nominal_aspect more.
      const double aspect_err =
        aspect > nominal_aspect
          ? (aspect - nominal_aspect) / std::max(0.5, nominal_aspect)
          : std::max(0.0, 0.45 * nominal_aspect - aspect) / std::max(0.5, nominal_aspect);
      const double aspect_score = std::exp(-1.5 * aspect_err * aspect_err);
      const double score = std::clamp(
        0.30 * parallel_score + 0.30 * ortho_score + 0.25 * length_score + 0.15 * aspect_score,
        0.05, 1.0);

      PairCandidate cand;
      cand.left_idx = i;
      cand.right_idx = j;
      cand.score = score;
      cand.aspect_ratio = aspect;
      cand.corners = corners;
      cand.center = 0.25f * (corners[0] + corners[1] + corners[2] + corners[3]);
      candidates.push_back(cand);
    }
  }

  // Greedy 1-to-1 assignment by descending quality score so one light bar never belongs to two
  // plates (critical for 4-plate robots showing two adjacent plates at ~45 deg).
  std::sort(
    candidates.begin(), candidates.end(),
    [](const PairCandidate & a, const PairCandidate & b) { return a.score > b.score; });

  std::vector<bool> light_used(lights.size(), false);
  for (const auto & cand : candidates) {
    if (light_used[cand.left_idx] || light_used[cand.right_idx]) continue;
    light_used[cand.left_idx] = true;
    light_used[cand.right_idx] = true;

    Armor armor;
    armor.corners = cand.corners;
    armor.center = cand.center;
    armor.number = params.default_number;
    armor.type = ArmorType::SMALL;
    armor.confidence = static_cast<float>(cand.score);
    armor.quarter_turns_ccw = 0;
    armor.pose_points_valid = true;
    armor.classfication_result = fmt::format("LB({}):{:.1f}%", armor.number, cand.score * 100.0);

    rm_interfaces::msg::DebugArmor debug;
    debug.center_x = static_cast<int>(armor.center.x);
    debug.type = armorTypeToString(armor.type);
    debug.number = armor.number;
    debug.confidence = armor.confidence;
    debug.area =
      static_cast<int>(std::lround(lights[cand.left_idx].area + lights[cand.right_idx].area));
    debug.aspect_ratio = cand.aspect_ratio;
    debug.fill_ratio = 0.5 * (lights[cand.left_idx].solidity + lights[cand.right_idx].solidity);
    debug.rejection_reason = rm_interfaces::msg::DebugArmor::ACCEPTED;
    debug.accepted = true;
    debug_out.data.push_back(std::move(debug));

    ++debug_out.classified_candidates;
    ++debug_out.filtered_candidates;
    armors.push_back(std::move(armor));
  }

  return armors;
}
}  // namespace fyt::auto_aim
