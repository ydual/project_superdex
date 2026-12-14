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

// Records the node positions of a scene's actors, one line per actor per frame, for the replays
// described in examples/README.md. Writes nothing unless REC_DIR is set.

#pragma once

#include "mochi_physics_test_fixture.h"

#include <mochi_physics/mochi_physics.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace mochi::examples::rec {

struct RecordedActor {
  Actor* actor;
  bool rigid;
};

inline std::FILE*& File() {
  static std::FILE* f = nullptr;
  return f;
}

inline std::vector<RecordedActor>& Actors() {
  static std::vector<RecordedActor> actors;
  return actors;
}

// Opens REC_DIR/<name>.txt and writes, per actor, "A <nodesPerElement> <numNodes> <rigid>" and its
// connectivity.
inline void Open(std::string const& name, std::vector<RecordedActor> actors) {
  char const* dir = std::getenv("REC_DIR");
  if (!dir) return;
  File() = std::fopen((std::string(dir) + "/" + name + ".txt").c_str(), "w");
  Actors() = actors;
  for (RecordedActor const& x : actors) {
    auto m = x.actor->GetMesh();
    std::fprintf(File(), "A %d %d %d\n", m.nodesPerElement, int(m.coordinates.size() / 3), int(x.rigid));
    for (int c : m.connectivity) std::fprintf(File(), "%d ", c);
    std::fprintf(File(), "\n");
  }
}

// Writes "F" and one line of world node positions per actor.
inline void Frame() {
  if (!File()) return;
  std::fprintf(File(), "F\n");
  for (RecordedActor const& x : Actors()) {
    if (x.rigid) {
      auto m = x.actor->GetMesh();
      auto T = x.actor->GetRootTransform();
      for (size_t i = 0; i < m.coordinates.size(); i += 3) {
        auto p = T.TransformPoint(Real3{m.coordinates[i], m.coordinates[i + 1], m.coordinates[i + 2]});
        std::fprintf(File(), "%.5f %.5f %.5f ", double(p[0]), double(p[1]), double(p[2]));
      }
    } else {
      for (auto const& p : test::GetWorldNodePositions(*x.actor, 3))
        std::fprintf(File(), "%.5f %.5f %.5f ", double(p[0]), double(p[1]), double(p[2]));
    }
    std::fprintf(File(), "\n");
  }
}

inline void Close() {
  if (File()) {
    std::fclose(File());
    File() = nullptr;
  }
}

} // namespace mochi::examples::rec
