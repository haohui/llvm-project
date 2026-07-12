; RUN: llc -mcpu=gfx942 -verify-machineinstrs -filetype=asm %s -o - | FileCheck -check-prefix=GFX942 %s

target triple = "amdgcn-amd-amdhsa"

@lds_tile = internal addrspace(3) global [4 x i32] undef, align 16

declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8.vgprcd(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg)
declare i32 @llvm.amdgcn.workitem.id.x()
declare <4 x i32> @llvm.amdgcn.raw.buffer.load.v4i32(<4 x i32>, i32, i32, i32)

; GFX942-LABEL: fp8_mfma_lds_operand:
; GFX942: ds_read_b128 a{{\[[0-9]+:[0-9]+\]}},
; GFX942-NOT: v_accvgpr_read_b32
; GFX942: v_mfma_f32_16x16x32_fp8_fp8 v{{\[[0-9]+:[0-9]+\]}}, a{{\[[0-9]+:[0-9]+\]}}, a{{\[[0-9]+:[0-9]+\]}}, 0
; GFX942: v_mfma_f32_16x16x32_fp8_fp8 v{{\[[0-9]+:[0-9]+\]}}, a{{\[[0-9]+:[0-9]+\]}}, a{{\[[0-9]+:[0-9]+\]}}, v{{\[[0-9]+:[0-9]+\]}}
define amdgpu_kernel void @fp8_mfma_lds_operand(ptr addrspace(1) %out, ptr addrspace(1) %x_ptr) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %tid64 = zext i32 %tid to i64
  %x_idx = shl nuw nsw i64 %tid64, 2
  %x_lane_ptr = getelementptr i32, ptr addrspace(1) %x_ptr, i64 %x_idx

  %a_raw = load <4 x i32>, ptr addrspace(1) %x_lane_ptr, align 16
  %a_128 = bitcast <4 x i32> %a_raw to i128
  %a_lo = trunc i128 %a_128 to i64
  %a_hi_shr = lshr i128 %a_128, 64
  %a_hi = trunc i128 %a_hi_shr to i64

  %b_ptr = getelementptr [4 x i32], ptr addrspace(3) @lds_tile, i32 0, i32 0
  %b_raw = load <4 x i32>, ptr addrspace(3) %b_ptr, align 16
  %b_128 = bitcast <4 x i32> %b_raw to i128
  %b_lo = trunc i128 %b_128 to i64
  %b_hi_shr = lshr i128 %b_128, 64
  %b_hi = trunc i128 %b_hi_shr to i64

  %acc0 = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8.vgprcd(i64 %a_lo, i64 %b_lo, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)
  %acc1 = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8.vgprcd(i64 %a_hi, i64 %b_hi, <4 x float> %acc0, i32 0, i32 0, i32 0)
  store <4 x float> %acc1, ptr addrspace(1) %out, align 16
  ret void
}

; GFX942-LABEL: fp8_mfma_buffer_phi_src0:
; GFX942: buffer_load_dwordx4 a{{\[[0-9]+:[0-9]+\]}}, v{{[0-9]+}}, s{{\[[0-9]+:[0-9]+\]}}, 0 offen
; GFX942: buffer_load_dwordx4 a{{\[[0-9]+:[0-9]+\]}}, v{{[0-9]+}}, s{{\[[0-9]+:[0-9]+\]}}, s{{[0-9]+}} offen
; GFX942-NOT: v_accvgpr_mov_b32
; GFX942-NOT: v_accvgpr_read_b32
; GFX942: v_mfma_f32_16x16x32_fp8_fp8 v{{\[[0-9]+:[0-9]+\]}}, a{{\[[0-9]+:[0-9]+\]}}, v{{\[[0-9]+:[0-9]+\]}}, 0
define amdgpu_kernel void @fp8_mfma_buffer_phi_src0(
    ptr addrspace(1) %out,
    <4 x i32> %w_rsrc,
    ptr addrspace(1) %x_ptr,
    i32 %iters) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %w_base_voffset = shl i32 %tid, 4
  %tid64 = zext i32 %tid to i64
  %x_base_idx = shl nuw nsw i64 %tid64, 1
  %x_lane_ptr = getelementptr i32, ptr addrspace(1) %x_ptr, i64 %x_base_idx

  %w0_raw = call <4 x i32> @llvm.amdgcn.raw.buffer.load.v4i32(<4 x i32> %w_rsrc, i32 %w_base_voffset, i32 0, i32 0)
  %x0_raw = load <2 x i32>, ptr addrspace(1) %x_lane_ptr, align 8
  %x0 = bitcast <2 x i32> %x0_raw to i64
  br label %loop

loop:
  %iter = phi i32 [ 0, %entry ], [ %next_iter, %body ]
  %woff = phi i32 [ 0, %entry ], [ %next_woff, %body ]
  %w_cur_raw = phi <4 x i32> [ %w0_raw, %entry ], [ %w1_raw, %body ]

  %w_cur_i128 = bitcast <4 x i32> %w_cur_raw to i128
  %w_cur_lo = trunc i128 %w_cur_i128 to i64
  %acc = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8.vgprcd(i64 %w_cur_lo, i64 %x0, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)

  %done = icmp eq i32 %iter, %iters
  br i1 %done, label %exit, label %body

body:
  %next_iter = add nuw nsw i32 %iter, 1
  %next_woff = add nuw nsw i32 %woff, 1024
  %w1_raw = call <4 x i32> @llvm.amdgcn.raw.buffer.load.v4i32(<4 x i32> %w_rsrc, i32 %w_base_voffset, i32 %next_woff, i32 0)
  br label %loop

exit:
  store <4 x float> %acc, ptr addrspace(1) %out, align 16
  ret void
}

; GFX942-LABEL: fp8_mfma_buffer_phi_src1:
; GFX942: buffer_load_dwordx4 a{{\[[0-9]+:[0-9]+\]}}, v{{[0-9]+}}, s{{\[[0-9]+:[0-9]+\]}}, 0 offen
; GFX942: buffer_load_dwordx4 a{{\[[0-9]+:[0-9]+\]}}, v{{[0-9]+}}, s{{\[[0-9]+:[0-9]+\]}}, s{{[0-9]+}} offen
; GFX942-NOT: v_accvgpr_mov_b32
; GFX942-NOT: v_accvgpr_read_b32
; GFX942: v_mfma_f32_16x16x32_fp8_fp8 v{{\[[0-9]+:[0-9]+\]}}, v{{\[[0-9]+:[0-9]+\]}}, a{{\[[0-9]+:[0-9]+\]}}, 0
define amdgpu_kernel void @fp8_mfma_buffer_phi_src1(
    ptr addrspace(1) %out,
    <4 x i32> %w_rsrc,
    ptr addrspace(1) %x_ptr,
    i32 %iters) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %w_base_voffset = shl i32 %tid, 4
  %tid64 = zext i32 %tid to i64
  %x_base_idx = shl nuw nsw i64 %tid64, 1
  %x_lane_ptr = getelementptr i32, ptr addrspace(1) %x_ptr, i64 %x_base_idx

  %w0_raw = call <4 x i32> @llvm.amdgcn.raw.buffer.load.v4i32(<4 x i32> %w_rsrc, i32 %w_base_voffset, i32 0, i32 0)
  %x0_raw = load <2 x i32>, ptr addrspace(1) %x_lane_ptr, align 8
  %x0 = bitcast <2 x i32> %x0_raw to i64
  br label %loop

loop:
  %iter = phi i32 [ 0, %entry ], [ %next_iter, %body ]
  %woff = phi i32 [ 0, %entry ], [ %next_woff, %body ]
  %w_cur_raw = phi <4 x i32> [ %w0_raw, %entry ], [ %w1_raw, %body ]

  %w_cur_i128 = bitcast <4 x i32> %w_cur_raw to i128
  %w_cur_lo = trunc i128 %w_cur_i128 to i64
  %acc = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8.vgprcd(i64 %x0, i64 %w_cur_lo, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)

  %done = icmp eq i32 %iter, %iters
  br i1 %done, label %exit, label %body

body:
  %next_iter = add nuw nsw i32 %iter, 1
  %next_woff = add nuw nsw i32 %woff, 1024
  %w1_raw = call <4 x i32> @llvm.amdgcn.raw.buffer.load.v4i32(<4 x i32> %w_rsrc, i32 %w_base_voffset, i32 %next_woff, i32 0)
  br label %loop

exit:
  store <4 x float> %acc, ptr addrspace(1) %out, align 16
  ret void
}
