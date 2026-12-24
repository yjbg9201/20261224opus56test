/*
 * 技巧（Gikou）の「指し手の実現確率」を、局面ごとに JSON で出力する補助プログラムです.
 *
 * 技巧のソースコードを取り込んでビルドするため、技巧と同じ GNU GPL v3 以降で配布します。
 *   技巧 (Gikou), a USI shogi (Japanese chess) playing engine.
 *   Copyright (C) 2016-2017 Yosuke Demura
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * ビルド: policy-tree build-gikou --source <技巧のリポジトリ>
 *
 * 使い方: gikou-policy <probability.bin> <progress.bin> [params.bin]
 *   起動すると {"ready":true,...} または {"error":...} を1行出力します。
 *   以後、標準入力の1行（USI の position コマンドの引数。例: startpos moves 7g7f）ごとに
 *   {"progress":0.026,"moves":{"6g6f":0.398,...}} または {"error":...} を1行出力します。
 */

// 重み g_weights は技巧の move_probability.cc の無名名前空間にあり、読み込むファイル名も固定されている。
// 技巧側を書き換えずに任意のファイルを読めるよう、この翻訳単位にソースごと取り込む。
#include "move_probability.cc"

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include "bitboard.h"
#include "evaluation.h"
#include "extended_board.h"
#include "huffman_code.h"
#include "mate1ply.h"
#include "material.h"
#include "psq.h"
#include "square.h"
#include "stats.h"
#include "zobrist.h"

namespace {

// params.bin を指定しない場合に使う駒の価値（技巧2 v2.0.2 配布版の params.bin の値）
const std::pair<PieceType, int> kGikou2Material[] = {
  {kPawn, 99}, {kLance, 265}, {kKnight, 286}, {kSilver, 441}, {kGold, 521}, {kBishop, 668}, {kRook, 729},
  {kPPawn, 615}, {kPLance, 540}, {kPKnight, 569}, {kPSilver, 573}, {kHorse, 957}, {kDragon, 1096},
};

/**
 * ファイルサイズが expected と一致することを確かめてから、先頭の size バイトを読み込みます.
 * 失敗した場合は、理由を標準出力に書き出して false を返します.
 */
bool ReadHead(const char* kind, const char* path, void* data, size_t size, size_t expected) {
  std::FILE* fp = std::fopen(path, "rb");
  if (fp == nullptr) {
    std::printf("{\"error\":\"open\",\"file\":\"%s\"}\n", kind);
    return false;
  }
  std::fseek(fp, 0, SEEK_END);
  const long actual = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  const bool size_is_ok = actual >= 0 && static_cast<unsigned long>(actual) == expected;
  const bool ok = size_is_ok && std::fread(data, size, 1, fp) == 1;
  std::fclose(fp);
  if (!ok) {
    std::printf("{\"error\":\"%s\",\"file\":\"%s\",\"expected\":%lu,\"actual\":%ld}\n",
                size_is_ok ? "read" : "size", kind, static_cast<unsigned long>(expected), actual);
  }
  return ok;
}

/**
 * main.cc と同じ順序で各種テーブルを初期化します（ファイルの読み込みだけを差し替えています）.
 */
bool Initialize(const char* probability, const char* progress, const char* params) {
  Square::Init();
  Bitboard::Init();
  ExtendedBoard::Init();
  Zobrist::Init();
  HuffmanCode::Init();
  InitMateInOnePly();
  Search::Init();
  PsqPair::Init();

  // 進行度（重みの内分に使う）
  if (!ReadHead("progress", progress, &Progress::weights, sizeof(Progress::weights),
                sizeof(Progress::weights))) {
    return false;
  }

  // 駒の価値（SEE の計算に使う）。params.bin のうち必要なのは、先頭にあるこの表だけ。
  static_assert(offsetof(EvalParameters, material) == 0, "");
  if (params != nullptr) {
    if (!ReadHead("params", params, &g_eval_params->material, sizeof(g_eval_params->material),
                  sizeof(EvalParameters))) {
      return false;
    }
  } else {
    for (PieceType pt : Piece::all_piece_types()) g_eval_params->material[pt] = kScoreZero;
    for (const auto& e : kGikou2Material) g_eval_params->material[e.first] = static_cast<Score>(e.second);
  }
  Material::Init();

  // 実現確率の重み
  g_weights.resize(kNumMoveFeatures);
  const size_t size = g_weights.size() * sizeof(PackedWeight);
  return ReadHead("probability", probability, &g_weights[0], size, size);
}

/**
 * "startpos [moves ...]" または "sfen <SFEN> [moves ...]" を読み込みます.
 */
bool ParseGame(const std::string& line, Position* const pos) {
  std::istringstream is(line);
  std::string token;
  is >> token;
  if (token == "startpos") {
    *pos = Position::CreateStartPosition();
  } else if (token == "sfen") {
    std::string board, side_to_move, hands, ply;
    if (!(is >> board >> side_to_move >> hands >> ply)) return false;
    *pos = Position::FromSfen(board + " " + side_to_move + " " + hands + " " + ply);
  } else {
    return false;
  }
  if (!pos->king_exists(kBlack) || !pos->king_exists(kWhite)) return false;
  if (!(is >> token)) return true;
  if (token != "moves") return false;
  while (is >> token) {
    if (token.length() != 4 && token.length() != 5) return false;
    const Move move = Move::FromSfen(token, *pos);
    if (!move.IsOk() || !pos->MoveIsLegal(move)) return false;
    pos->MakeMove(move);
  }
  return true;
}

void PrintProbabilities(const Position& pos) {
  std::printf("{\"progress\":%.9g,\"moves\":{", Progress::EstimateProgress(pos));
  SimpleMoveList<kAllMoves, true> legal_moves(pos);
  if (legal_moves.size() > 0) {  // 合法手がない局面では ComputeProbabilities() を呼べない
    // 探索中に得られる統計（ヒストリー値など）は、すべてゼロとする。
    // これは技巧が teacher_data.cc で実現確率を単独の方策として使うときと同じ呼び出し方である。
    HistoryStats history;
    GainsStats gains;
    history.Clear();
    gains.Clear();
    const auto probabilities =
        MoveProbability::ComputeProbabilities(pos, history, gains, nullptr, nullptr);
    const char* separator = "";
    for (const ExtMove& ext_move : legal_moves) {
      std::printf("%s\"%s\":%.9g", separator, ext_move.move.ToSfen().c_str(),
                  static_cast<double>(probabilities.at(ext_move.move.ToUint32())));
      separator = ",";
    }
  }
  std::printf("}}\n");
}

} // namespace

int main(int argc, char* argv[]) {
  if (argc != 3 && argc != 4) {
    std::fprintf(stderr, "Usage: %s <probability.bin> <progress.bin> [params.bin]\n", argv[0]);
    return 2;
  }
  if (!Initialize(argv[1], argv[2], argc == 4 ? argv[3] : nullptr)) {
    return 1;
  }
  std::printf("{\"ready\":true,\"features\":%d}\n", kNumMoveFeatures);
  std::fflush(stdout);

  for (std::string line; std::getline(std::cin, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    Position pos;
    if (ParseGame(line, &pos)) {
      PrintProbabilities(pos);
    } else {
      std::printf("{\"error\":\"position\"}\n");
    }
    std::fflush(stdout);
  }
  return 0;
}
