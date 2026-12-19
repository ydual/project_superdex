/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Entry point of mochi_physics_examples. Each experiment is a gtest case, so one is chosen with
// --gtest_filter (see examples/README.md). Unlike the unit tests, a warning or error logged by the
// library does not fail the run: it is printed with a "MOCHI WARNING" / "MOCHI ERROR" prefix, so a
// run's log can be checked for them.

#include <mochi_core/mochi_init.h>
#include <mochi_core/test/mochi_test_helpers.hpp>
#include <mochi_core/utils/log.h>

#include <cstdio>

namespace {
void PrintLog(mochi::LogChannel channel, char const* msg, char const* file, int line) {
  if (channel == mochi::LogChannel::Warning || channel == mochi::LogChannel::Error)
    std::printf("MOCHI %s (%s:%d): %s", channel == mochi::LogChannel::Warning ? "WARNING" : "ERROR", file, line, msg);
}
} // namespace

int main(int argc, char** argv) {
  mochi::Initialize();
  mochi::test::InitUnitTest(argc, argv);
  mochi::SetLogCallback(&PrintLog);
  int exitCode = RUN_ALL_TESTS();
  mochi::ShutDown();
  return exitCode;
}
