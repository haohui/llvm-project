; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -stop-after=twoaddressinstruction -verify-machineinstrs < %s | FileCheck %s --check-prefix=ISEL
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -global-isel -global-isel-abort=1 -stop-after=twoaddressinstruction -verify-machineinstrs < %s | FileCheck %s --check-prefix=ISEL
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -verify-machineinstrs < %s | FileCheck %s --check-prefix=GCN
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --check-prefix=GCN
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -amdgpu-mfma-vgpr-form -stop-after=twoaddressinstruction -verify-machineinstrs < %s | FileCheck %s --check-prefix=VGPR-ISEL
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -amdgpu-mfma-vgpr-form -verify-machineinstrs < %s | FileCheck %s --check-prefix=VGPR

declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k.tied(<4 x i16>, <4 x i16>, <4 x float>, i32 immarg, i32 immarg, i32 immarg)

define <4 x float> @mfma_f32_16x16x16bf16_1k_tied(<4 x i16> %src0, <4 x i16> %src1, <4 x float> %src2) {
; ISEL-LABEL: name: mfma_f32_16x16x16bf16_1k_tied
; ISEL: %[[DST:[0-9]+]]:areg_128_align2 = V_MFMA_F32_16X16X16BF16_1K_TIED_e64 {{.*}}, %[[DST]], 0, 0, 0

; GCN-LABEL: mfma_f32_16x16x16bf16_1k_tied:
; GCN: v_mfma_f32_16x16x16bf16_1k [[DST:a\[[0-9:]+\]]], {{.*}}, [[DST]]

; VGPR-ISEL-LABEL: name: mfma_f32_16x16x16bf16_1k_tied
; VGPR-ISEL: %[[DST:[0-9]+]]:vreg_128_align2 = V_MFMA_F32_16X16X16BF16_1K_TIED_vgprcd_e64 {{.*}}, %[[DST]], 0, 0, 0

; VGPR-LABEL: mfma_f32_16x16x16bf16_1k_tied:
; VGPR: v_mfma_f32_16x16x16bf16_1k [[DST:v\[[0-9:]+\]]], {{.*}}, [[DST]]

  %result = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k.tied(<4 x i16> %src0, <4 x i16> %src1, <4 x float> %src2, i32 0, i32 0, i32 0)
  ret <4 x float> %result
}
