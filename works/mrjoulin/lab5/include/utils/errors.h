/**
 * @file errors.h
 * @brief Exception types. main() turns them into exit codes.
 */

#ifndef LAB5_UTILS_ERRORS_H
#define LAB5_UTILS_ERRORS_H

#include <stdexcept>

namespace lab5 {

/** Bad arguments or bad input data. Exit code 2. */
class InputError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/** CUDA, library or file system failure at run time. Exit code 1. */
class RuntimeFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

}  // namespace lab5

#endif  // LAB5_UTILS_ERRORS_H
