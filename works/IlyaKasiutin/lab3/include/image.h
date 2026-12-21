#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<std::uint8_t> pixels;
};

// 8-битный PNG без прозрачности: серый (channels = 1) или RGB (channels = 3).
bool LoadPng(const std::string& path, Image& image, std::string& error);

bool SaveGrayPng(const std::string& path,
                 const std::vector<std::uint8_t>& pixels, int width, int height,
                 std::string& error);
