//===------------- GCNFoldMFMASrc0Copies.cpp ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Fold stitched 64-bit AGPR operands back to direct super-register subranges
// before PHI elimination.
//
// This targets machine SSA patterns of the form:
//   %src:areg_128_align2 = ...
//   %lo:vgpr_32 = COPY %src.sub0
//   %hi:vgpr_32 = COPY %src.sub1
//   %tmp0:vreg_64_align2 = REG_SEQUENCE %lo, %subreg.sub0, %hi, %subreg.sub1
//   %tmp:vreg_64_align2 = COPY %tmp0
//   %phi:vreg_64_align2 = PHI %tmp, ...
//
// Rewriting the existing PHI / use operands to %src.sub0_sub1 avoids carrying
// the stitched COPY/REG_SEQUENCE chain into the post-SSA pipeline, where
// reconstructing the same shape is too late and runs into scheduler / emitter
// constraints for AGPR subranges.
//
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "SIInstrInfo.h"
#include "SIRegisterInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "gcn-fold-mfma-src0-copies"

namespace {

static bool isFP8VgprcdMFMA(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case AMDGPU::V_MFMA_F32_16X16X32_BF8_BF8_vgprcd_e64:
  case AMDGPU::V_MFMA_F32_16X16X32_BF8_FP8_vgprcd_e64:
  case AMDGPU::V_MFMA_F32_16X16X32_FP8_BF8_vgprcd_e64:
  case AMDGPU::V_MFMA_F32_16X16X32_FP8_FP8_vgprcd_e64:
  case AMDGPU::V_MFMA_F32_32X32X16_BF8_BF8_vgprcd_e64:
  case AMDGPU::V_MFMA_F32_32X32X16_BF8_FP8_vgprcd_e64:
  case AMDGPU::V_MFMA_F32_32X32X16_FP8_BF8_vgprcd_e64:
  case AMDGPU::V_MFMA_F32_32X32X16_FP8_FP8_vgprcd_e64:
    return true;
  default:
    return false;
  }
}

class GCNFoldMFMASrc0Copies : public MachineFunctionPass {
public:
  static char ID;

  GCNFoldMFMASrc0Copies() : MachineFunctionPass(ID) {
    initializeGCNFoldMFMASrc0CopiesPass(*PassRegistry::getPassRegistry());
  }

  StringRef getPassName() const override {
    return "Fold MFMA src0 copies";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override;

private:
  struct FoldCandidate {
    Register SuperReg;
    unsigned SuperSubReg = AMDGPU::NoSubRegister;
    SmallVector<MachineInstr *, 4> CleanupInstrs;
  };

  struct SplitPHIIncoming {
    MachineBasicBlock *Pred = nullptr;
    Register RegA;
    unsigned SubRegA = AMDGPU::NoSubRegister;
    Register RegB;
    unsigned SubRegB = AMDGPU::NoSubRegister;
  };

  struct SplitPHIPairCandidate {
    Register RegA;
    Register RegB;
    unsigned SubRegA = AMDGPU::NoSubRegister;
    unsigned SubRegB = AMDGPU::NoSubRegister;
    MachineInstr *PHIA = nullptr;
    MachineInstr *PHIB = nullptr;
    const TargetRegisterClass *SuperRC = nullptr;
    SmallVector<SplitPHIIncoming, 4> Incoming;
    Register NewReg;
  };

  MachineRegisterInfo *MRI = nullptr;
  const SIRegisterInfo *TRI = nullptr;
  const TargetInstrInfo *TII = nullptr;

  mutable DenseMap<std::pair<unsigned, unsigned>, unsigned> SubRegCache;

  unsigned getSubReg(unsigned Offset, unsigned Size) const;
  MachineInstr *getUniqueVRegDef(Register Reg) const;
  Register stripWholeCopies(Register Reg,
                            SmallVectorImpl<MachineInstr *> &Cleanup) const;
  std::optional<FoldCandidate> matchFoldCandidate(Register Reg) const;
  bool canRewriteOperand(const MachineOperand &MO) const;
  bool isMFMASrcUse(const MachineOperand &MO) const;
  bool isDirectAGPR64Operand(const MachineOperand &MO) const;
  std::optional<unsigned>
  getDirectSplitOccurrence(const MachineInstr &PHI, unsigned OperandIdx,
                           Register SuperReg, unsigned SubReg) const;
  bool hasCompatibleDirectSplitSource(Register RegA, Register RegB,
                                      unsigned SubRegA,
                                      unsigned SubRegB) const;
  std::optional<SplitPHIPairCandidate>
  matchSplitPHIPair(Register RegA, Register RegB) const;
  bool foldSplitPHIPairs(SmallDenseSet<Register, 8> &ClearKillRegs) const;
  bool promoteFoldedPhiClasses() const;
  static bool defsAreDead(const MachineInstr &MI, const MachineRegisterInfo &MRI);
};

class GCNPromoteMFMASrc0AGPRs : public MachineFunctionPass {
public:
  static char ID;

  GCNPromoteMFMASrc0AGPRs() : MachineFunctionPass(ID) {
    initializeGCNPromoteMFMASrc0AGPRsPass(*PassRegistry::getPassRegistry());
  }

  StringRef getPassName() const override {
    return "Promote MFMA src carriers to AGPR";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override;

private:
  MachineRegisterInfo *MRI = nullptr;
  const SIRegisterInfo *TRI = nullptr;
  const TargetInstrInfo *TII = nullptr;

  bool isMFMASrcSubRegUse(const MachineOperand &MO) const;
  bool isMFMAAccumulatorUse(const MachineOperand &MO) const;
  bool isPromotableLoadDef(const MachineInstr &MI) const;
  bool defsSupportAGPR(Register Reg,
                       const SmallDenseSet<Register, 32> &PromoteRegs) const;
  bool useSupportsVGPR(const MachineOperand &MO) const;
  bool hasDirectVGPRUse(Register Reg) const;
  void collectVGPRWeb(Register Reg, SmallDenseSet<Register, 64> &PreferRegs) const;
};

} // namespace

unsigned GCNFoldMFMASrc0Copies::getSubReg(unsigned Offset, unsigned Size) const {
  const auto [It, Inserted] = SubRegCache.try_emplace({Offset, Size}, 0);
  if (Inserted) {
    for (unsigned Idx = 1, End = TRI->getNumSubRegIndices(); Idx != End; ++Idx) {
      if (TRI->getSubRegIdxOffset(Idx) == Offset &&
          TRI->getSubRegIdxSize(Idx) == Size) {
        It->second = Idx;
        break;
      }
    }
  }

  return It->second;
}

MachineInstr *GCNFoldMFMASrc0Copies::getUniqueVRegDef(Register Reg) const {
  MachineInstr *DefMI = nullptr;
  for (MachineInstr &MI : MRI->def_instructions(Reg)) {
    if (DefMI)
      return nullptr;
    DefMI = &MI;
  }
  return DefMI;
}

Register GCNFoldMFMASrc0Copies::stripWholeCopies(
    Register Reg, SmallVectorImpl<MachineInstr *> &Cleanup) const {
  SmallDenseSet<Register, 4> Seen;

  while (Seen.insert(Reg).second) {
    MachineInstr *DefMI = getUniqueVRegDef(Reg);
    if (!DefMI || !DefMI->isCopy())
      break;

    MachineOperand &Dst = DefMI->getOperand(0);
    MachineOperand &Src = DefMI->getOperand(1);
    if (!Dst.isReg() || !Src.isReg() || Dst.getReg() != Reg ||
        Dst.getSubReg() != AMDGPU::NoSubRegister ||
        Src.getSubReg() != AMDGPU::NoSubRegister || !Src.getReg().isVirtual())
      break;

    Cleanup.push_back(DefMI);
    Reg = Src.getReg();
  }

  return Reg;
}

std::optional<GCNFoldMFMASrc0Copies::FoldCandidate>
GCNFoldMFMASrc0Copies::matchFoldCandidate(Register Reg) const {
  const TargetRegisterClass *DstRC = MRI->getRegClassOrNull(Reg);
  if (!DstRC || TRI->getRegSizeInBits(*DstRC) != 64)
    return std::nullopt;

  FoldCandidate Candidate;
  Register SeqReg = stripWholeCopies(Reg, Candidate.CleanupInstrs);
  MachineInstr *SeqMI = getUniqueVRegDef(SeqReg);
  if (!SeqMI || SeqMI->getOpcode() != TargetOpcode::REG_SEQUENCE)
    return std::nullopt;

  struct SliceInfo {
    unsigned DstOffset = 0;
    unsigned DstSize = 0;
    unsigned SrcOffset = 0;
  };

  SmallVector<SliceInfo, 4> Slices;
  std::optional<unsigned> BaseOffset;

  for (unsigned OpIdx = 1, End = SeqMI->getNumOperands(); OpIdx + 1 < End;
       OpIdx += 2) {
    MachineOperand &ValMO = SeqMI->getOperand(OpIdx);
    MachineOperand &IdxMO = SeqMI->getOperand(OpIdx + 1);
    if (!ValMO.isReg() || !ValMO.getReg().isVirtual() || ValMO.getSubReg() ||
        !IdxMO.isImm())
      return std::nullopt;

    unsigned DstSubReg = IdxMO.getImm();
    if (DstSubReg == AMDGPU::NoSubRegister)
      return std::nullopt;

    Register SliceReg = ValMO.getReg();
    SliceReg = stripWholeCopies(SliceReg, Candidate.CleanupInstrs);

    MachineInstr *SliceDefMI = getUniqueVRegDef(SliceReg);
    if (!SliceDefMI || !SliceDefMI->isCopy())
      return std::nullopt;

    MachineOperand &SliceDst = SliceDefMI->getOperand(0);
    MachineOperand &SliceSrc = SliceDefMI->getOperand(1);
    if (!SliceDst.isReg() || !SliceSrc.isReg() || SliceDst.getReg() != SliceReg ||
        SliceDst.getSubReg() != AMDGPU::NoSubRegister ||
        SliceSrc.getSubReg() == AMDGPU::NoSubRegister ||
        !SliceSrc.getReg().isVirtual())
      return std::nullopt;

    unsigned DstOffset = TRI->getSubRegIdxOffset(DstSubReg);
    unsigned DstSize = TRI->getSubRegIdxSize(DstSubReg);
    unsigned SrcOffset = TRI->getSubRegIdxOffset(SliceSrc.getSubReg());
    unsigned SrcSize = TRI->getSubRegIdxSize(SliceSrc.getSubReg());
    if (DstSize != SrcSize || SrcOffset < DstOffset)
      return std::nullopt;

    if (!Candidate.SuperReg)
      Candidate.SuperReg = SliceSrc.getReg();
    else if (Candidate.SuperReg != SliceSrc.getReg())
      return std::nullopt;

    unsigned ThisBase = SrcOffset - DstOffset;
    if (!BaseOffset)
      BaseOffset = ThisBase;
    else if (*BaseOffset != ThisBase)
      return std::nullopt;

    Candidate.CleanupInstrs.push_back(SliceDefMI);
    Slices.push_back({DstOffset, DstSize, SrcOffset});
  }

  if (!Candidate.SuperReg || Slices.empty())
    return std::nullopt;

  const TargetRegisterClass *SuperRC = MRI->getRegClassOrNull(Candidate.SuperReg);
  if (!SuperRC || !TRI->isAGPRClass(SuperRC) ||
      TRI->getRegSizeInBits(*SuperRC) <= 64)
    return std::nullopt;

  sort(Slices, [](const SliceInfo &LHS, const SliceInfo &RHS) {
    return LHS.DstOffset < RHS.DstOffset;
  });

  unsigned CoveredBits = 0;
  for (const SliceInfo &Slice : Slices) {
    if (Slice.DstOffset != CoveredBits)
      return std::nullopt;
    CoveredBits += Slice.DstSize;
  }
  if (CoveredBits != 64)
    return std::nullopt;

  Candidate.SuperSubReg = getSubReg(*BaseOffset, 64);
  if (Candidate.SuperSubReg == AMDGPU::NoSubRegister)
    return std::nullopt;

  Candidate.CleanupInstrs.push_back(SeqMI);
  return Candidate;
}

bool GCNFoldMFMASrc0Copies::canRewriteOperand(const MachineOperand &MO) const {
  if (!MO.isReg() || !MO.isUse() || MO.getSubReg() != AMDGPU::NoSubRegister ||
      MO.isTied())
    return false;

  const MachineInstr *MI = MO.getParent();
  return MI && (MI->isPHI() || isMFMASrcUse(MO));
}

bool GCNFoldMFMASrc0Copies::isMFMASrcUse(const MachineOperand &MO) const {
  const MachineInstr *MI = MO.getParent();
  return MI && isFP8VgprcdMFMA(*MI) && MO.isUse() &&
         (MO.getOperandNo() == 1 || MO.getOperandNo() == 2) &&
         MO.getSubReg() == AMDGPU::NoSubRegister && !MO.isTied();
}

bool GCNFoldMFMASrc0Copies::isDirectAGPR64Operand(const MachineOperand &MO) const {
  if (!MO.isReg() || !MO.getReg().isVirtual() ||
      MO.getSubReg() == AMDGPU::NoSubRegister)
    return false;

  const TargetRegisterClass *RC = MRI->getRegClassOrNull(MO.getReg());
  return RC && TRI->isAGPRClass(RC) &&
         TRI->getSubRegIdxSize(MO.getSubReg()) == 64;
}

std::optional<unsigned> GCNFoldMFMASrc0Copies::getDirectSplitOccurrence(
    const MachineInstr &PHI, unsigned OperandIdx, Register SuperReg,
    unsigned SubReg) const {
  if (!PHI.isPHI() || OperandIdx + 1 >= PHI.getNumOperands())
    return std::nullopt;

  const MachineOperand &InMO = PHI.getOperand(OperandIdx);
  const MachineOperand &PredMO = PHI.getOperand(OperandIdx + 1);
  if (!PredMO.isMBB() || !InMO.isReg() || InMO.getReg() != SuperReg ||
      InMO.getSubReg() != SubReg)
    return std::nullopt;

  unsigned Occurrence = 0;
  const MachineBasicBlock *MBB = PHI.getParent();
  for (const MachineInstr &OtherPHI : MBB->phis()) {
    if (&OtherPHI == &PHI)
      break;

    if (OperandIdx + 1 >= OtherPHI.getNumOperands())
      continue;

    const MachineOperand &OtherInMO = OtherPHI.getOperand(OperandIdx);
    const MachineOperand &OtherPredMO = OtherPHI.getOperand(OperandIdx + 1);
    if (!OtherPredMO.isMBB() || OtherPredMO.getMBB() != PredMO.getMBB() ||
        !OtherInMO.isReg() || OtherInMO.getReg() != SuperReg ||
        OtherInMO.getSubReg() != SubReg)
      continue;

    ++Occurrence;
  }

  return Occurrence;
}

bool GCNFoldMFMASrc0Copies::hasCompatibleDirectSplitSource(
    Register RegA, Register RegB, unsigned SubRegA, unsigned SubRegB) const {
  MachineInstr *PHIA = getUniqueVRegDef(RegA);
  MachineInstr *PHIB = getUniqueVRegDef(RegB);
  if (!PHIA || !PHIB || !PHIA->isPHI() || !PHIB->isPHI() ||
      PHIA->getParent() != PHIB->getParent() ||
      PHIA->getNumOperands() != PHIB->getNumOperands())
    return false;

  for (unsigned OpIdx = 1, End = PHIA->getNumOperands(); OpIdx < End;
       OpIdx += 2) {
    const MachineOperand &InAMO = PHIA->getOperand(OpIdx);
    const MachineOperand &PredAMO = PHIA->getOperand(OpIdx + 1);
    const MachineOperand &InBMO = PHIB->getOperand(OpIdx);
    const MachineOperand &PredBMO = PHIB->getOperand(OpIdx + 1);

    if (!PredAMO.isMBB() || !PredBMO.isMBB() ||
        PredAMO.getMBB() != PredBMO.getMBB() || !InAMO.isReg() ||
        !InBMO.isReg() || !InAMO.getReg().isVirtual() ||
        !InBMO.getReg().isVirtual() ||
        InAMO.getSubReg() == AMDGPU::NoSubRegister ||
        InBMO.getSubReg() == AMDGPU::NoSubRegister)
      continue;

    const TargetRegisterClass *SuperRCA = MRI->getRegClassOrNull(InAMO.getReg());
    const TargetRegisterClass *SuperRCB = MRI->getRegClassOrNull(InBMO.getReg());
    if (!SuperRCA || !SuperRCB || InAMO.getReg() != InBMO.getReg() ||
        TRI->getRegSizeInBits(*SuperRCA) != 128 ||
        TRI->getRegSizeInBits(*SuperRCB) != 128 ||
        TRI->getSubRegIdxSize(InAMO.getSubReg()) != 64 ||
        TRI->getSubRegIdxSize(InBMO.getSubReg()) != 64)
      continue;

    if (InAMO.getSubReg() == SubRegA && InBMO.getSubReg() == SubRegB)
      return true;
  }

  return false;
}

std::optional<GCNFoldMFMASrc0Copies::SplitPHIPairCandidate>
GCNFoldMFMASrc0Copies::matchSplitPHIPair(Register RegA, Register RegB) const {
  if (RegA == RegB)
    return std::nullopt;

  const TargetRegisterClass *RCA = MRI->getRegClassOrNull(RegA);
  const TargetRegisterClass *RCB = MRI->getRegClassOrNull(RegB);
  if (!RCA || !RCB || TRI->getRegSizeInBits(*RCA) != 64 ||
      TRI->getRegSizeInBits(*RCB) != 64)
    return std::nullopt;

  MachineInstr *PHIA = getUniqueVRegDef(RegA);
  MachineInstr *PHIB = getUniqueVRegDef(RegB);
  if (!PHIA || !PHIB || !PHIA->isPHI() || !PHIB->isPHI() ||
      PHIA->getParent() != PHIB->getParent() ||
      PHIA->getNumOperands() != PHIB->getNumOperands())
    return std::nullopt;

  SplitPHIPairCandidate Candidate;
  Candidate.RegA = RegA;
  Candidate.RegB = RegB;
  Candidate.PHIA = PHIA;
  Candidate.PHIB = PHIB;

  bool SawDirectSource = false;

  for (unsigned OpIdx = 1, End = PHIA->getNumOperands(); OpIdx < End;
       OpIdx += 2) {
    const MachineOperand &InAMO = PHIA->getOperand(OpIdx);
    const MachineOperand &PredAMO = PHIA->getOperand(OpIdx + 1);
    const MachineOperand &InBMO = PHIB->getOperand(OpIdx);
    const MachineOperand &PredBMO = PHIB->getOperand(OpIdx + 1);

    if (!PredAMO.isMBB() || !PredBMO.isMBB() ||
        PredAMO.getMBB() != PredBMO.getMBB() || !InAMO.isReg() ||
        !InBMO.isReg() || !InAMO.getReg().isVirtual() ||
        !InBMO.getReg().isVirtual())
      return std::nullopt;

    SplitPHIIncoming Incoming;
    Incoming.Pred = PredAMO.getMBB();
    Incoming.RegA = InAMO.getReg();
    Incoming.SubRegA = InAMO.getSubReg();
    Incoming.RegB = InBMO.getReg();
    Incoming.SubRegB = InBMO.getSubReg();

    const bool HasDirectSubRegs =
        Incoming.SubRegA != AMDGPU::NoSubRegister &&
        Incoming.SubRegB != AMDGPU::NoSubRegister;
    if (!HasDirectSubRegs) {
      if (Incoming.SubRegA != AMDGPU::NoSubRegister ||
          Incoming.SubRegB != AMDGPU::NoSubRegister)
        return std::nullopt;
      Candidate.Incoming.push_back(Incoming);
      continue;
    }

    const TargetRegisterClass *SuperRCA =
        MRI->getRegClassOrNull(Incoming.RegA);
    const TargetRegisterClass *SuperRCB =
        MRI->getRegClassOrNull(Incoming.RegB);
    if (!SuperRCA || !SuperRCB || Incoming.RegA != Incoming.RegB ||
        TRI->getRegSizeInBits(*SuperRCA) != 128 ||
        TRI->getRegSizeInBits(*SuperRCB) != 128 ||
        TRI->getSubRegIdxSize(Incoming.SubRegA) != 64 ||
        TRI->getSubRegIdxSize(Incoming.SubRegB) != 64 ||
        Incoming.SubRegA == Incoming.SubRegB)
      return std::nullopt;

    std::optional<unsigned> OccurrenceA =
        getDirectSplitOccurrence(*PHIA, OpIdx, Incoming.RegA, Incoming.SubRegA);
    std::optional<unsigned> OccurrenceB =
        getDirectSplitOccurrence(*PHIB, OpIdx, Incoming.RegB, Incoming.SubRegB);
    if (!OccurrenceA || !OccurrenceB || *OccurrenceA != *OccurrenceB)
      return std::nullopt;

    if (Candidate.SubRegA == AMDGPU::NoSubRegister) {
      Candidate.SubRegA = Incoming.SubRegA;
      Candidate.SubRegB = Incoming.SubRegB;
    } else if (Candidate.SubRegA != Incoming.SubRegA ||
               Candidate.SubRegB != Incoming.SubRegB) {
      return std::nullopt;
    }

    Candidate.SuperRC =
        Candidate.SuperRC
            ? TRI->getCommonSubClass(Candidate.SuperRC, SuperRCA)
            : SuperRCA;
    if (!Candidate.SuperRC)
      return std::nullopt;

    Candidate.Incoming.push_back(Incoming);
    SawDirectSource = true;
  }

  if (!SawDirectSource || Candidate.SubRegA == AMDGPU::NoSubRegister ||
      Candidate.SubRegB == AMDGPU::NoSubRegister)
    return std::nullopt;

  for (const SplitPHIIncoming &Incoming : Candidate.Incoming) {
    if (Incoming.SubRegA != AMDGPU::NoSubRegister ||
        Incoming.SubRegB != AMDGPU::NoSubRegister)
      continue;

    if (!hasCompatibleDirectSplitSource(Incoming.RegA, Incoming.RegB,
                                        Candidate.SubRegA,
                                        Candidate.SubRegB))
      return std::nullopt;
  }

  return Candidate;
}

bool GCNFoldMFMASrc0Copies::foldSplitPHIPairs(
    SmallDenseSet<Register, 8> &ClearKillRegs) const {
  SmallVector<SplitPHIPairCandidate, 16> Candidates;
  DenseMap<Register, unsigned> RegToCandidate;

  for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
    Register RegA = Register::index2VirtReg(I);
    if (RegToCandidate.contains(RegA))
      continue;

    const TargetRegisterClass *RCA = MRI->getRegClassOrNull(RegA);
    if (!RCA || TRI->getRegSizeInBits(*RCA) != 64)
      continue;

    MachineInstr *PHIA = getUniqueVRegDef(RegA);
    if (!PHIA || !PHIA->isPHI())
      continue;

    SmallVector<Register, 4> Matches;
    for (unsigned J = I + 1; J != E; ++J) {
      Register RegB = Register::index2VirtReg(J);
      if (RegToCandidate.contains(RegB))
        continue;

      std::optional<SplitPHIPairCandidate> Candidate =
          matchSplitPHIPair(RegA, RegB);
      if (Candidate)
        Matches.push_back(RegB);
    }

    if (Matches.size() != 1)
      continue;

    std::optional<SplitPHIPairCandidate> Candidate =
        matchSplitPHIPair(RegA, Matches.front());
    if (!Candidate)
      continue;

    unsigned Idx = Candidates.size();
    Candidates.push_back(*Candidate);
    RegToCandidate[RegA] = Idx;
    RegToCandidate[Matches.front()] = Idx;
  }

  if (Candidates.empty())
    return false;

  SmallDenseSet<unsigned, 16> ActiveCandidates;
  for (unsigned I = 0, E = Candidates.size(); I != E; ++I)
    ActiveCandidates.insert(I);

  auto IsCandidatePHI = [&](const MachineInstr *MI) {
    for (unsigned Idx : ActiveCandidates) {
      if (Candidates[Idx].PHIA == MI || Candidates[Idx].PHIB == MI)
        return true;
    }
    return false;
  };

  bool Changed;
  do {
    Changed = false;

    SmallVector<unsigned, 4> Invalid;
    for (unsigned Idx : ActiveCandidates) {
      const SplitPHIPairCandidate &Candidate = Candidates[Idx];

      bool IncomingOK = true;
      for (const SplitPHIIncoming &Incoming : Candidate.Incoming) {
        const bool IsDirect =
            Incoming.SubRegA != AMDGPU::NoSubRegister &&
            Incoming.SubRegB != AMDGPU::NoSubRegister;
        if (IsDirect)
          continue;

        auto ItA = RegToCandidate.find(Incoming.RegA);
        auto ItB = RegToCandidate.find(Incoming.RegB);
        if (ItA == RegToCandidate.end() || ItB == RegToCandidate.end() ||
            ItA->second != ItB->second ||
            !ActiveCandidates.contains(ItA->second)) {
          IncomingOK = false;
          break;
        }

        const SplitPHIPairCandidate &Src = Candidates[ItA->second];
        const bool SameOrder =
            Incoming.RegA == Src.RegA && Incoming.RegB == Src.RegB &&
            Candidate.SubRegA == Src.SubRegA &&
            Candidate.SubRegB == Src.SubRegB;
        const bool SwappedOrder =
            Incoming.RegA == Src.RegB && Incoming.RegB == Src.RegA &&
            Candidate.SubRegA == Src.SubRegB &&
            Candidate.SubRegB == Src.SubRegA;
        if (!SameOrder && !SwappedOrder) {
          IncomingOK = false;
          break;
        }
      }

      if (!IncomingOK) {
        Invalid.push_back(Idx);
        continue;
      }

      auto UsesOK = [&](Register Reg) {
        for (MachineOperand &MO : MRI->reg_nodbg_operands(Reg)) {
          if (!MO.isUse())
            continue;
          if (IsCandidatePHI(MO.getParent()))
            continue;
          if (!canRewriteOperand(MO))
            return false;
        }
        return true;
      };

      if (!UsesOK(Candidate.RegA) || !UsesOK(Candidate.RegB))
        Invalid.push_back(Idx);
    }

    for (unsigned Idx : Invalid)
      Changed |= ActiveCandidates.erase(Idx);
  } while (Changed);

  if (ActiveCandidates.empty())
    return false;

  auto ResolveIncomingSuperReg =
      [&](const SplitPHIPairCandidate &Candidate,
          const SplitPHIIncoming &Incoming) -> Register {
    const bool IsDirect =
        Incoming.SubRegA != AMDGPU::NoSubRegister &&
        Incoming.SubRegB != AMDGPU::NoSubRegister;
    if (IsDirect)
      return Incoming.RegA;

    unsigned SrcIdx = RegToCandidate.lookup(Incoming.RegA);
    return Candidates[SrcIdx].NewReg;
  };

  for (unsigned Idx : ActiveCandidates)
    Candidates[Idx].NewReg =
        MRI->createVirtualRegister(Candidates[Idx].SuperRC);

  for (unsigned Idx : ActiveCandidates) {
    SplitPHIPairCandidate &Candidate = Candidates[Idx];
    MachineInstrBuilder NewPHI =
        BuildMI(*Candidate.PHIA->getParent(),
                Candidate.PHIA->getParent()->getFirstNonPHI(),
                Candidate.PHIA->getDebugLoc(), TII->get(TargetOpcode::PHI),
                Candidate.NewReg);
    for (const SplitPHIIncoming &Incoming : Candidate.Incoming)
      NewPHI.addReg(ResolveIncomingSuperReg(Candidate, Incoming))
          .addMBB(Incoming.Pred);
  }

  for (unsigned Idx : ActiveCandidates) {
    const SplitPHIPairCandidate &Candidate = Candidates[Idx];

    auto RewriteUses = [&](Register OldReg, unsigned SubReg) {
      SmallVector<MachineOperand *, 8> Uses;
      for (MachineOperand &MO : MRI->reg_nodbg_operands(OldReg)) {
        if (!MO.isUse() || IsCandidatePHI(MO.getParent()))
          continue;
        Uses.push_back(&MO);
      }

      for (MachineOperand *MO : Uses) {
        MO->setReg(Candidate.NewReg);
        MO->setSubReg(SubReg);
        MO->setIsKill(false);
      }
    };

    RewriteUses(Candidate.RegA, Candidate.SubRegA);
    RewriteUses(Candidate.RegB, Candidate.SubRegB);
    ClearKillRegs.insert(Candidate.RegA);
    ClearKillRegs.insert(Candidate.RegB);
    ClearKillRegs.insert(Candidate.NewReg);
  }

  for (unsigned Idx : ActiveCandidates) {
    Candidates[Idx].PHIA->eraseFromParent();
    Candidates[Idx].PHIB->eraseFromParent();
  }

  return true;
}

bool GCNPromoteMFMASrc0AGPRs::isMFMASrcSubRegUse(const MachineOperand &MO) const {
  if (!MO.isReg() || !MO.isUse() || !MO.getSubReg() || MO.isTied())
    return false;

  const MachineInstr *MI = MO.getParent();
  return MI && isFP8VgprcdMFMA(*MI) &&
         (MO.getOperandNo() == 1 || MO.getOperandNo() == 2) &&
         TRI->getSubRegIdxSize(MO.getSubReg()) == 64;
}

bool GCNPromoteMFMASrc0AGPRs::isMFMAAccumulatorUse(
    const MachineOperand &MO) const {
  if (!MO.isReg() || !MO.isUse() || MO.getSubReg() != AMDGPU::NoSubRegister ||
      MO.isTied())
    return false;

  const MachineInstr *MI = MO.getParent();
  return MI && isFP8VgprcdMFMA(*MI) && MO.getOperandNo() == 3;
}

bool GCNPromoteMFMASrc0AGPRs::isPromotableLoadDef(const MachineInstr &MI) const {
  switch (MI.getOpcode()) {
  case AMDGPU::BUFFER_LOAD_DWORDX4_OFFEN:
  case AMDGPU::BUFFER_LOAD_DWORDX4_OFFSET:
  case AMDGPU::DS_READ_B128:
  case AMDGPU::DS_READ_B128_gfx7:
  case AMDGPU::DS_READ_B128_gfx9:
  case AMDGPU::DS_READ_B128_gfx10:
  case AMDGPU::DS_READ_B128_gfx11:
  case AMDGPU::DS_READ_B128_gfx12:
  case AMDGPU::DS_READ_B128_vi:
  case AMDGPU::GLOBAL_LOAD_DWORDX4:
  case AMDGPU::GLOBAL_LOAD_DWORDX4_SADDR:
    return true;
  default:
    return false;
  }
}

bool GCNPromoteMFMASrc0AGPRs::defsSupportAGPR(
    Register Reg, const SmallDenseSet<Register, 32> &PromoteRegs) const {
  bool HasDef = false;

  for (MachineInstr &MI : MRI->def_instructions(Reg)) {
    HasDef = true;

    if (MI.getOpcode() == TargetOpcode::IMPLICIT_DEF)
      continue;

    if (MI.isCopy()) {
      const MachineOperand &SrcMO = MI.getOperand(1);
      if (!SrcMO.isReg() || SrcMO.getSubReg() != AMDGPU::NoSubRegister ||
          !SrcMO.getReg().isVirtual())
        return false;

      Register SrcReg = SrcMO.getReg();
      const TargetRegisterClass *SrcRC = MRI->getRegClassOrNull(SrcReg);
      if ((SrcRC && TRI->isAGPRClass(SrcRC)) || PromoteRegs.contains(SrcReg))
        continue;
      return false;
    }

    if (!isPromotableLoadDef(MI))
      return false;
  }

  return HasDef;
}

bool GCNPromoteMFMASrc0AGPRs::useSupportsVGPR(const MachineOperand &MO) const {
  if (!MO.isReg() || !MO.isUse() || !MO.getReg().isVirtual())
    return false;

  if (isMFMAAccumulatorUse(MO) || MO.getParent()->isPHI())
    return true;

  const MachineInstr &MI = *MO.getParent();
  switch (MI.getOpcode()) {
  case TargetOpcode::COPY:
  case TargetOpcode::REG_SEQUENCE:
  case TargetOpcode::INSERT_SUBREG:
  case TargetOpcode::EXTRACT_SUBREG:
  case TargetOpcode::SUBREG_TO_REG: {
    const MachineOperand &DstMO = MI.getOperand(0);
    if (!DstMO.isReg() || !DstMO.getReg().isVirtual())
      return false;
    const TargetRegisterClass *DstRC = MRI->getRegClassOrNull(DstMO.getReg());
    return DstRC && TRI->getEquivalentVGPRClass(DstRC);
  }
  default:
    break;
  }

  const TargetRegisterClass *RC = MRI->getRegClassOrNull(MO.getReg());
  if (!RC)
    return false;

  const TargetRegisterClass *VGPRRC = TRI->getEquivalentVGPRClass(RC);
  if (!VGPRRC)
    return false;

  if (MO.getSubReg() != AMDGPU::NoSubRegister) {
    VGPRRC = TRI->getSubRegisterClass(VGPRRC, MO.getSubReg());
    if (!VGPRRC)
      return false;
  }

  const TargetRegisterClass *OpRC =
      TII->getRegClass(TII->get(MI.getOpcode()), MI.getOperandNo(&MO), TRI);
  return !OpRC || TRI->getCommonSubClass(OpRC, VGPRRC);
}

bool GCNPromoteMFMASrc0AGPRs::hasDirectVGPRUse(Register Reg) const {
  const TargetRegisterClass *RC = MRI->getRegClassOrNull(Reg);
  if (!RC || !TRI->hasAGPRs(RC) || !TRI->getEquivalentVGPRClass(RC))
    return false;

  bool HasUse = false;

  for (MachineOperand &MO : MRI->reg_nodbg_operands(Reg)) {
    if (!MO.isUse())
      continue;

    HasUse = true;
    if (isMFMAAccumulatorUse(MO) || isMFMASrcSubRegUse(MO) ||
        MO.getParent()->isPHI())
      continue;

    return useSupportsVGPR(MO);
  }

  return false && HasUse;
}

void GCNPromoteMFMASrc0AGPRs::collectVGPRWeb(
    Register Reg, SmallDenseSet<Register, 64> &PreferRegs) const {
  SmallVector<Register, 16> Worklist = {Reg};

  while (!Worklist.empty()) {
    Register Cur = Worklist.pop_back_val();
    const TargetRegisterClass *RC = MRI->getRegClassOrNull(Cur);
    if (!RC || !TRI->hasAGPRs(RC) || !TRI->getEquivalentVGPRClass(RC))
      continue;
    if (!PreferRegs.insert(Cur).second)
      continue;

    for (MachineInstr &DefMI : MRI->def_instructions(Cur)) {
      if (DefMI.getOpcode() == TargetOpcode::IMPLICIT_DEF ||
          isFP8VgprcdMFMA(DefMI))
        continue;

      if (DefMI.isCopy()) {
        const MachineOperand &SrcMO = DefMI.getOperand(1);
        if (!SrcMO.isReg() || !SrcMO.getReg().isVirtual())
          continue;
        const TargetRegisterClass *SrcRC =
            MRI->getRegClassOrNull(SrcMO.getReg());
        if (SrcRC && TRI->hasAGPRs(SrcRC))
          Worklist.push_back(SrcMO.getReg());
        continue;
      }

      if (DefMI.isPHI()) {
        for (unsigned OpIdx = 1, End = DefMI.getNumOperands(); OpIdx < End;
             OpIdx += 2) {
          const MachineOperand &SrcMO = DefMI.getOperand(OpIdx);
          if (!SrcMO.isReg() || !SrcMO.getReg().isVirtual())
            continue;
          const TargetRegisterClass *SrcRC =
              MRI->getRegClassOrNull(SrcMO.getReg());
          if (SrcRC && TRI->hasAGPRs(SrcRC))
            Worklist.push_back(SrcMO.getReg());
        }
      }
    }
  }
}

bool GCNFoldMFMASrc0Copies::promoteFoldedPhiClasses() const {
  SmallDenseSet<Register, 32> PromoteRegs;
  SmallDenseSet<Register, 8> PromoteUndefRegs;

  bool Changed;
  do {
    Changed = false;

    for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
      Register Reg = Register::index2VirtReg(I);
      if (PromoteRegs.contains(Reg))
        continue;

      const TargetRegisterClass *RC = MRI->getRegClassOrNull(Reg);
      if (!RC || TRI->isAGPRClass(RC) || TRI->getRegSizeInBits(*RC) != 64)
        continue;

      MachineInstr *DefMI = getUniqueVRegDef(Reg);
      if (!DefMI || !DefMI->isPHI())
        continue;

      bool HasUse = false;
      bool UsesOk = true;
      for (MachineOperand &MO : MRI->reg_nodbg_operands(Reg)) {
        if (!MO.isUse())
          continue;
        HasUse = true;
        if (MO.getParent()->isPHI())
          continue;
        if (isMFMASrcUse(MO))
          continue;
        UsesOk = false;
        break;
      }
      if (!HasUse || !UsesOk)
        continue;

      bool IncomingOk = true;
      for (unsigned OpIdx = 1, End = DefMI->getNumOperands(); OpIdx < End;
           OpIdx += 2) {
        MachineOperand &InMO = DefMI->getOperand(OpIdx);
        if (!InMO.isReg()) {
          IncomingOk = false;
          break;
        }

        Register InReg = InMO.getReg();
        if (!InReg.isVirtual()) {
          IncomingOk = false;
          break;
        }

        if (InMO.isUndef()) {
          PromoteUndefRegs.insert(InReg);
          continue;
        }

        if (InMO.getSubReg() != AMDGPU::NoSubRegister) {
          if (!isDirectAGPR64Operand(InMO)) {
            IncomingOk = false;
            break;
          }
          continue;
        }

        if (!PromoteRegs.contains(InReg)) {
          IncomingOk = false;
          break;
        }
      }

      if (!IncomingOk)
        continue;

      PromoteRegs.insert(Reg);
      Changed = true;
    }
  } while (Changed);

  bool PromotedAny = false;
  auto PromoteToAGPR = [&](Register Reg) {
    const TargetRegisterClass *RC = MRI->getRegClassOrNull(Reg);
    if (!RC || TRI->isAGPRClass(RC) || TRI->getRegSizeInBits(*RC) != 64)
      return false;

    const TargetRegisterClass *AGPRRC = TRI->getEquivalentAGPRClass(RC);
    if (!AGPRRC)
      return false;

    MRI->setRegClass(Reg, AGPRRC);
    return true;
  };

  for (Register Reg : PromoteRegs)
    PromotedAny |= PromoteToAGPR(Reg);

  for (Register Reg : PromoteUndefRegs) {
    if (!MRI->def_empty(Reg))
      continue;
    PromotedAny |= PromoteToAGPR(Reg);
  }

  return PromotedAny;
}

bool GCNFoldMFMASrc0Copies::defsAreDead(const MachineInstr &MI,
                                        const MachineRegisterInfo &MRI) {
  bool SawDef = false;
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.isDef())
      continue;
    if (!MO.getReg().isVirtual())
      return false;
    SawDef = true;
    if (!MRI.use_nodbg_empty(MO.getReg()))
      return false;
  }
  return SawDef;
}

bool GCNFoldMFMASrc0Copies::runOnMachineFunction(MachineFunction &MF) {
  MRI = &MF.getRegInfo();
  TRI = static_cast<const SIRegisterInfo *>(MRI->getTargetRegisterInfo());
  TII = MF.getSubtarget().getInstrInfo();

  bool HasFP8Vgprcd = llvm::any_of(MF, [](const MachineBasicBlock &MBB) {
    return llvm::any_of(MBB, [](const MachineInstr &MI) {
      return isFP8VgprcdMFMA(MI);
    });
  });
  if (!HasFP8Vgprcd)
    return false;

  bool Changed = false;
  SmallPtrSet<MachineInstr *, 16> CleanupInstrs;
  SmallDenseSet<Register, 8> ClearKillRegs;

  for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    std::optional<FoldCandidate> Candidate = matchFoldCandidate(Reg);
    if (!Candidate)
      continue;

    SmallVector<MachineOperand *, 8> Uses;
    bool Rewritable = true;
    for (MachineOperand &MO : MRI->reg_nodbg_operands(Reg)) {
      if (!MO.isUse())
        continue;
      if (!canRewriteOperand(MO)) {
        Rewritable = false;
        break;
      }
      Uses.push_back(&MO);
    }

    if (!Rewritable || Uses.empty())
      continue;

    LLVM_DEBUG(dbgs() << "fold stitched copy " << printReg(Reg, TRI) << " -> "
                      << printReg(Candidate->SuperReg, TRI) << '.'
                      << TRI->getSubRegIndexName(Candidate->SuperSubReg) << '\n');

    for (MachineOperand *MO : Uses) {
      MO->setReg(Candidate->SuperReg);
      MO->setSubReg(Candidate->SuperSubReg);
      MO->setIsKill(false);
    }

    if (MRI->use_nodbg_empty(Reg)) {
      for (MachineInstr *MI : Candidate->CleanupInstrs)
        CleanupInstrs.insert(MI);
    }

    ClearKillRegs.insert(Reg);
    ClearKillRegs.insert(Candidate->SuperReg);
    Changed = true;
  }

  if (Changed) {
    bool Erased;
    do {
      Erased = false;
      SmallVector<MachineInstr *, 16> Worklist(CleanupInstrs.begin(),
                                               CleanupInstrs.end());
      for (MachineInstr *MI : Worklist) {
        if (!defsAreDead(*MI, *MRI))
          continue;
        CleanupInstrs.erase(MI);
        MI->eraseFromParent();
        Erased = true;
      }
    } while (Erased);
  }

  Changed |= foldSplitPHIPairs(ClearKillRegs);
  if (!Changed)
    return false;

  for (Register Reg : ClearKillRegs)
    MRI->clearKillFlags(Reg);
  Changed |= promoteFoldedPhiClasses();
  MRI->verifyUseLists();

  return true;
}

bool GCNPromoteMFMASrc0AGPRs::runOnMachineFunction(MachineFunction &MF) {
  MRI = &MF.getRegInfo();
  TRI = static_cast<const SIRegisterInfo *>(MRI->getTargetRegisterInfo());
  TII = MF.getSubtarget().getInstrInfo();

  bool HasFP8Vgprcd = llvm::any_of(MF, [](const MachineBasicBlock &MBB) {
    return llvm::any_of(MBB, [](const MachineInstr &MI) {
      return isFP8VgprcdMFMA(MI);
    });
  });
  if (!HasFP8Vgprcd)
    return false;

  SmallDenseSet<Register, 32> PromoteRegs;
  bool Changed;
  do {
    Changed = false;

    for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
      Register Reg = Register::index2VirtReg(I);
      if (PromoteRegs.contains(Reg))
        continue;

      const TargetRegisterClass *RC = MRI->getRegClassOrNull(Reg);
      if (!RC || TRI->isAGPRClass(RC) || TRI->getRegSizeInBits(*RC) <= 64)
        continue;

      const TargetRegisterClass *AGPRRC = TRI->getEquivalentAGPRClass(RC);
      if (!AGPRRC)
        continue;

      bool HasUse = false;
      bool UsesOk = true;
      for (MachineOperand &MO : MRI->reg_nodbg_operands(Reg)) {
        if (!MO.isUse())
          continue;
        HasUse = true;
        if (!isMFMASrcSubRegUse(MO)) {
          UsesOk = false;
          break;
        }
      }
      if (!HasUse || !UsesOk)
        continue;

      if (!defsSupportAGPR(Reg, PromoteRegs))
        continue;
      PromoteRegs.insert(Reg);
      Changed = true;
    }
  } while (Changed);

  bool PromotedAny = false;
  for (Register Reg : PromoteRegs) {
    const TargetRegisterClass *RC = MRI->getRegClass(Reg);
    MRI->setRegClass(Reg, TRI->getEquivalentAGPRClass(RC));
    PromotedAny = true;
  }

  SmallDenseSet<Register, 64> PreferVGPRRegs;
  for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    if (PromoteRegs.contains(Reg) || !hasDirectVGPRUse(Reg))
      continue;
    collectVGPRWeb(Reg, PreferVGPRRegs);
  }

  bool PreferredAny = false;
  for (Register Reg : PreferVGPRRegs) {
    if (PromoteRegs.contains(Reg))
      continue;

    bool UsesOk = true;
    for (MachineOperand &MO : MRI->reg_nodbg_operands(Reg)) {
      if (!MO.isUse())
        continue;
      if (!useSupportsVGPR(MO)) {
        UsesOk = false;
        break;
      }
    }
    if (!UsesOk)
      continue;

    const TargetRegisterClass *RC = MRI->getRegClassOrNull(Reg);
    const TargetRegisterClass *VGPRRC =
        RC ? TRI->getEquivalentVGPRClass(RC) : nullptr;
    if (!VGPRRC)
      continue;

    MRI->setRegClass(Reg, VGPRRC);
    PreferredAny = true;
  }

  return PromotedAny || PreferredAny;
}

char GCNFoldMFMASrc0Copies::ID;
char GCNPromoteMFMASrc0AGPRs::ID;

char &llvm::GCNFoldMFMASrc0CopiesID = GCNFoldMFMASrc0Copies::ID;
char &llvm::GCNPromoteMFMASrc0AGPRsID = GCNPromoteMFMASrc0AGPRs::ID;

INITIALIZE_PASS_BEGIN(GCNFoldMFMASrc0Copies, "gcn-fold-mfma-src0-copies",
                      "Fold MFMA src0 copies", false, false)
INITIALIZE_PASS_END(GCNFoldMFMASrc0Copies, "gcn-fold-mfma-src0-copies",
                    "Fold MFMA src0 copies", false, false)

INITIALIZE_PASS_BEGIN(GCNPromoteMFMASrc0AGPRs, "gcn-promote-mfma-src0-agprs",
                      "Promote MFMA src0 carriers to AGPR", false, false)
INITIALIZE_PASS_END(GCNPromoteMFMASrc0AGPRs, "gcn-promote-mfma-src0-agprs",
                    "Promote MFMA src0 carriers to AGPR", false, false)
