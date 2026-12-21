cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

# stb (чтение/запись PNG) хранится в репозитории с расширением .header, чтобы его не трогал
# clang-format. Восстанавливаем настоящее имя файла в build/.
set(STB_DIR ${CMAKE_CURRENT_BINARY_DIR}/stb)
configure_file(vendor/stb_image.header ${STB_DIR}/stb_image.h COPYONLY)
configure_file(vendor/stb_image_write.header ${STB_DIR}/stb_image_write.h COPYONLY)

add_executable(submission src/main.cu src/kernels.cu)
target_include_directories(submission PRIVATE include ${STB_DIR})
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Замеры времени. Для сдачи нужна только цель submission.
add_executable(bench tests/bench.cu src/kernels.cu)
target_include_directories(bench PRIVATE include)
set_target_properties(bench PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Эксперименты: куда уходит время в ядрах.
add_executable(experiments tests/experiments.cu src/kernels.cu)
target_include_directories(experiments PRIVATE include)
set_target_properties(experiments PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
