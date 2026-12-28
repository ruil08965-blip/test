#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/rendering/DynamicLines.hh>
#include <gazebo/rendering/RenderTypes.hh>
#include <gazebo/rendering/Visual.hh>

namespace gazebo
{

class SimBallisticsVisualPlugin : public VisualPlugin
{
public:
  SimBallisticsVisualPlugin() = default;

  ~SimBallisticsVisualPlugin() override
  {
    pre_render_conn_.reset();
    if (sock_fd_ >= 0) {
      ::close(sock_fd_);
      sock_fd_ = -1;
    }
  }

  void Load(rendering::VisualPtr _visual, sdf::ElementPtr _sdf) override
  {
    visual_ = _visual;
    if (!visual_) {
      return;
    }

    // GUI-only visibility so Gazebo camera sensors NEVER see trajectories or hit/miss overlays
    visual_->SetVisibilityFlags(GZ_VISIBILITY_GUI);

    // Only open UDP receiver and allocate OGRE lines inside gzclient (0.00% overhead in gzserver)
    if (!IsGzClientProcess()) {
      return;
    }

    int port = 17492;
    if (_sdf && _sdf->HasElement("udp_port")) {
      port = _sdf->Get<int>("udp_port");
    }
    if (const char * env_port = std::getenv("SIM_BALLISTICS_UDP_PORT")) {
      const int parsed = std::atoi(env_port);
      if (parsed > 1024 && parsed < 65535) {
        port = parsed;
      }
    }

    yellow_lines_ = CreateLine("Gazebo/YellowGlow");
    green_lines_ = CreateLine("Gazebo/GreenGlow");
    red_lines_ = CreateLine("Gazebo/RedGlow");

    OpenUdpSocket(port);
    pre_render_conn_ = event::Events::ConnectPreRender(
      std::bind(&SimBallisticsVisualPlugin::OnPreRender, this));
  }

private:
  static constexpr uint32_t kMagic = 0x53425631u;  // "SBV1"
  static constexpr uint16_t kMaxSegsPerColor = 512;

  struct PacketHeader
  {
    uint32_t magic;
    uint16_t n_yellow;
    uint16_t n_green;
    uint16_t n_red;
    uint16_t reserved;
  };

  static bool IsGzClientProcess()
  {
    std::ifstream ifs("/proc/self/comm");
    std::string comm;
    if (std::getline(ifs, comm)) {
      return comm.find("gzclient") != std::string::npos;
    }
    return false;
  }

  rendering::DynamicLines * CreateLine(const std::string & material)
  {
    auto * line = visual_->CreateDynamicLine(rendering::RENDERING_LINE_LIST);
    line->setMaterial(material);
    line->setVisibilityFlags(GZ_VISIBILITY_GUI);
    line->setCastShadows(false);
    // Prime with a degenerate hidden segment so OGRE hardware buffer is valid before first packet
    line->AddPoint(0.0, 0.0, -10.0);
    line->AddPoint(0.0, 0.0, -10.001);
    line->Update();
    return line;
  }

  void OpenUdpSocket(int port)
  {
    sock_fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (sock_fd_ < 0) {
      return;
    }
    int reuse = 1;
    ::setsockopt(sock_fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    int rcvbuf = 262144;
    ::setsockopt(sock_fd_, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    const int flags = ::fcntl(sock_fd_, F_GETFL, 0);
    if (flags >= 0) {
      ::fcntl(sock_fd_, F_SETFL, flags | O_NONBLOCK);
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(sock_fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
      ::close(sock_fd_);
      sock_fd_ = -1;
    }
  }

  static void FillLine(rendering::DynamicLines * line, const float * coords, uint16_t count)
  {
    if (!line) {
      return;
    }
    line->Clear();
    if (count == 0) {
      line->AddPoint(0.0, 0.0, -10.0);
      line->AddPoint(0.0, 0.0, -10.001);
    } else {
      for (uint16_t i = 0; i < count; ++i) {
        const float * s = coords + static_cast<size_t>(i) * 6u;
        line->AddPoint(s[0], s[1], s[2]);
        line->AddPoint(s[3], s[4], s[5]);
      }
    }
    line->Update();
  }

  void OnPreRender()
  {
    if (sock_fd_ < 0) {
      return;
    }
    // Drain queue and keep only the newest frame to ensure zero visual lag
    ssize_t latest_len = -1;
    for (int i = 0; i < 32; ++i) {
      const ssize_t n = ::recv(sock_fd_, rx_buf_.data(), rx_buf_.size(), 0);
      if (n <= 0) {
        break;
      }
      latest_len = n;
    }
    if (latest_len < static_cast<ssize_t>(sizeof(PacketHeader))) {
      return;
    }

    PacketHeader hdr{};
    std::memcpy(&hdr, rx_buf_.data(), sizeof(PacketHeader));
    if (hdr.magic != kMagic) {
      return;
    }
    if (
      hdr.n_yellow > kMaxSegsPerColor || hdr.n_green > kMaxSegsPerColor ||
      hdr.n_red > kMaxSegsPerColor)
    {
      return;
    }
    const size_t total_segs =
      static_cast<size_t>(hdr.n_yellow) + hdr.n_green + hdr.n_red;
    const size_t expected_bytes = sizeof(PacketHeader) + total_segs * 6u * sizeof(float);
    if (static_cast<size_t>(latest_len) < expected_bytes) {
      return;
    }

    const float * ptr = reinterpret_cast<const float *>(rx_buf_.data() + sizeof(PacketHeader));
    FillLine(yellow_lines_, ptr, hdr.n_yellow);
    ptr += static_cast<size_t>(hdr.n_yellow) * 6u;
    FillLine(green_lines_, ptr, hdr.n_green);
    ptr += static_cast<size_t>(hdr.n_green) * 6u;
    FillLine(red_lines_, ptr, hdr.n_red);
  }

  rendering::VisualPtr visual_;
  rendering::DynamicLines * yellow_lines_{nullptr};
  rendering::DynamicLines * green_lines_{nullptr};
  rendering::DynamicLines * red_lines_{nullptr};
  event::ConnectionPtr pre_render_conn_;
  int sock_fd_{-1};
  std::vector<uint8_t> rx_buf_{std::vector<uint8_t>(65536u, 0u)};
};

GZ_REGISTER_VISUAL_PLUGIN(SimBallisticsVisualPlugin)

}  // namespace gazebo
