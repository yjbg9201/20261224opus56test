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
 * 使い方: gikou-policy <probability.bin> [progress.bin]
 *   progress.bin を省略すると、進行度を近似式で求めます。
 *   起動すると {"ready":true,...} または {"error":...} を1行出力します。
 *   以後、標準入力の1行（USI の position コマンドの引数。例: startpos moves 7g7f）ごとに
 *   {"progress":0.026,"moves":{"6g6f":0.398,...}} または {"error":...} を1行出力します。
 */

// 重み g_weights は技巧の move_probability.cc の無名名前空間にあり、読み込むファイル名も固定されている。
// 技巧側を書き換えずに任意のファイルを読めるよう、この翻訳単位にソースごと取り込む。
#include "move_probability.cc"

#include <algorithm>
#include <cmath>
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

// 駒の価値（技巧2 v2.0.2 配布版の params.bin にある値）。駒交換の損得（SEE）などの特徴を求めるのに使う。
// 評価関数の本体は選択率の計算に関係しないので、params.bin は読まない。
const std::pair<PieceType, int> kMaterial[] = {
  {kPawn, 99}, {kLance, 265}, {kKnight, 286}, {kSilver, 441}, {kGold, 521}, {kBishop, 668}, {kRook, 729},
  {kPPawn, 615}, {kPLance, 540}, {kPKnight, 569}, {kPSilver, 573}, {kHorse, 957}, {kDragon, 1096},
};

// 進行度の近似式の係数（1/1000 単位）。[駒の種類][駒の持ち主から見た段（一段目〜九段目）]
//
// 本来の進行度は、玉の位置と各駒の位置の組み合わせごとの重み（progress.bin、約17万個）から求める。
// ここでは駒の種類と段だけで決まる重みに簡略化し、技巧2の progress.bin による値に合うよう、
// 自己対局の約2万局面で最小二乗法により係数を決めた。別の対局の約6,200局面で比べると、
// 本来の進行度を使う場合と選択率が最大の手が94%の局面で一致し、選択率のずれ（全変動距離）は平均3.8%である。
const int kProgressBias = 1882;
const int kProgressOnBoard[][9] = {
  {   0,    6,   25,   20,   -6,  -18,  -27,   -2,   22},  // 歩
  {   0,   76,   14,   52,    7,   20,   -5,    7,  -21},  // 香
  {   0,    0,   35,   81,    6,   28,  -27,   40,  -53},  // 桂
  {  70,   77,   32,   18,   -5,  -28,  -43,  -50,  -75},  // 銀
  {  27,   46,   36,    4,  -19,  -54,  -89, -107, -121},  // 金・と・成香・成桂・成銀
  {  29,   18,   23,    0,   -8,  -11,  -18,  -31,  -39},  // 角
  {  41,   79,   64,  -41,  -40,  -41,  -41,  -70,  -59},  // 飛
  { -29,  -17,   -2,   43,   81,   99,  -26,  -73,  -77},  // 玉
  {   2,   27,    0,   26,   19,  -11,    0,   38,  -46},  // 馬
  {  22,   41,    4,    5,   55,   16,  -32,   -4,    2},  // 龍
};
const std::pair<PieceType, int> kProgressInHand[] = {
  {kPawn, 5}, {kLance, 1}, {kKnight, -5}, {kSilver, 5}, {kGold, -3}, {kBishop, -18}, {kRook, -2},
};

bool g_has_progress_file = false;

/**
 * 進行度（0.0 から 1.0 まで。値が大きいほど終盤）を求めます.
 */
double ComputeProgress(const Position& pos) {
  if (g_has_progress_file) {
    return Progress::EstimateProgress(pos);
  }
  int sum = kProgressBias;
  for (Square s : Square::all_squares()) {
    const Piece piece = pos.piece_on(s);
    if (piece == kNoPiece) continue;
    const PieceType pt = piece.type();
    const int row = pt == kHorse ? 8 : pt == kDragon ? 9 : pt > kKing ? kGold - 1 : pt - 1;
    sum += kProgressOnBoard[row][s.relative_square(piece.color()).rank()];
  }
  for (Color c : {kBlack, kWhite}) {
    for (const auto& e : kProgressInHand) sum += e.second * pos.hand(c).count(e.first);
  }
  return std::tanh(std::max(sum, 0) / 1000.0);  // 序盤はほぼ手数に比例して増え、1 に近づくと頭打ちになる
}

/**
 * ファイルをすべて読み込みます. 大きさが size と違う場合は失敗とします.
 * 失敗した場合は、理由を標準出力に書き出して false を返します.
 */
bool ReadFile(const char* kind, const char* path, void* data, size_t size) {
  std::FILE* fp = std::fopen(path, "rb");
  if (fp == nullptr) {
    std::printf("{\"error\":\"open\",\"file\":\"%s\"}\n", kind);
    return false;
  }
  std::fseek(fp, 0, SEEK_END);
  const long actual = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  const bool size_is_ok = actual >= 0 && static_cast<unsigned long>(actual) == size;
  const bool ok = size_is_ok && std::fread(data, size, 1, fp) == 1;
  std::fclose(fp);
  if (!ok) {
    std::printf("{\"error\":\"%s\",\"file\":\"%s\",\"expected\":%lu,\"actual\":%ld}\n",
                size_is_ok ? "read" : "size", kind, static_cast<unsigned long>(size), actual);
  }
  return ok;
}

/**
 * main.cc と同じ順序で各種テーブルを初期化します（ファイルの読み込みだけを差し替えています）.
 */
bool Initialize(const char* probability, const char* progress) {
  Square::Init();
  Bitboard::Init();
  ExtendedBoard::Init();
  Zobrist::Init();
  HuffmanCode::Init();
  InitMateInOnePly();
  Search::Init();
  PsqPair::Init();

  if (progress != nullptr) {
    if (!ReadFile("progress", progress, &Progress::weights, sizeof(Progress::weights))) return false;
    g_has_progress_file = true;
  }

  for (PieceType pt : Piece::all_piece_types()) g_eval_params->material[pt] = kScoreZero;
  for (const auto& e : kMaterial) g_eval_params->material[e.first] = static_cast<Score>(e.second);
  Material::Init();

  g_weights.resize(kNumMoveFeatures);
  return ReadFile("probability", probability, &g_weights[0], g_weights.size() * sizeof(PackedWeight));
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
  // MoveProbability::ComputeProbabilities() と同じ手順。進行度の求め方だけを選べるようにしている。
  // 探索中に得られる統計（ヒストリー値など）は、すべてゼロとする。
  // これは技巧が teacher_data.cc で実現確率を単独の方策として使うときと同じ使い方である。
  HistoryStats history;
  GainsStats gains;
  history.Clear();
  gains.Clear();
  const PositionInfo pos_info(pos, history, gains, nullptr, nullptr);
  const SimpleMoveList<kAllMoves, true> legal_moves(pos);
  PositionSample sample;
  sample.progress = ComputeProgress(pos);
  for (const ExtMove& ext_move : legal_moves) {
    sample.features.push_back(ExtractMoveFeatures(ext_move.move, pos, pos_info));
  }

  std::printf("{\"progress\":%.9g,\"moves\":{", sample.progress);
  if (legal_moves.size() > 0) {  // 合法手がない局面では確率を計算できない
    const std::valarray<double> probabilities = ComputeMoveProbabilities(sample);
    for (size_t i = 0; i < legal_moves.size(); ++i) {
      std::printf("%s\"%s\":%.9g", i == 0 ? "" : ",", legal_moves[i].move.ToSfen().c_str(), probabilities[i]);
    }
  }
  std::printf("}}\n");
}

} // namespace

int main(int argc, char* argv[]) {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr, "Usage: %s <probability.bin> [progress.bin]\n", argv[0]);
    return 2;
  }
  if (!Initialize(argv[1], argc == 3 ? argv[2] : nullptr)) {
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
