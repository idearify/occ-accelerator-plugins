#ifndef OCC_ACCEL_MINI_IR_H
#define OCC_ACCEL_MINI_IR_H

#include "occ/occ.h"
#include "occ/occ_ext.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OCC_MINI_IR_MAX_KERNELS 16
#define OCC_MINI_IR_MAX_PARAMS  16
#define OCC_MINI_IR_MAX_INSTRS  128
#define OCC_MINI_IR_MAX_REGS    32

typedef enum occ_mini_opcode_t {
    OCC_MINI_OP_NOP = 0,
    OCC_MINI_OP_LET_BUILTIN,
    OCC_MINI_OP_CONST_F32,
    OCC_MINI_OP_CONST_U32,
    OCC_MINI_OP_IF_GE_RET,
    OCC_MINI_OP_LOAD,
    OCC_MINI_OP_STORE,
    OCC_MINI_OP_ADD,
    OCC_MINI_OP_SUB,
    OCC_MINI_OP_MUL,
    OCC_MINI_OP_DIV,
    OCC_MINI_OP_FMA,
    OCC_MINI_OP_RELU,
    OCC_MINI_OP_SCALE
} occ_mini_opcode_t;

typedef enum occ_mini_builtin_t {
    OCC_MINI_BUILTIN_GLOBAL_ID_X = 0,
    OCC_MINI_BUILTIN_GLOBAL_ID_Y = 1,
    OCC_MINI_BUILTIN_BLOCK_ID_X  = 2,
    OCC_MINI_BUILTIN_THREAD_ID_X = 3,
    OCC_MINI_BUILTIN_BLOCK_DIM_X = 4
} occ_mini_builtin_t;

typedef struct occ_mini_instr_t {
    uint32_t op;
    uint32_t dst;
    uint32_t src0;
    uint32_t src1;
    uint32_t src2;
    uint32_t flags; /* bit 0: src1 is param index */
    float    imm_f32;
    uint32_t imm_u32;
} occ_mini_instr_t;

typedef struct occ_mini_kernel_t {
    char name[64];
    char param_names[OCC_MINI_IR_MAX_PARAMS][32];
    uint32_t param_count;
    occ_mini_instr_t instrs[OCC_MINI_IR_MAX_INSTRS];
    uint32_t instr_count;
} occ_mini_kernel_t;

typedef struct occ_mini_module_t {
    occ_mini_kernel_t kernels[OCC_MINI_IR_MAX_KERNELS];
    uint32_t kernel_count;
    char source_format[64];
} occ_mini_module_t;

/* Parse and execute canonical "occ.ir.v1" text */
occ_status_t occ_mini_ir_parse(const char* text, size_t size, occ_mini_module_t* out_mod);
const occ_mini_kernel_t* occ_mini_ir_find_kernel(const occ_mini_module_t* mod, const char* name);
occ_status_t occ_mini_ir_execute(const occ_mini_kernel_t* kernel,
                                 occ_launch_config_t cfg,
                                 void** kernel_args,
                                 size_t arg_count);

/* Emit PTX 3.0 (sm_30+) source for every kernel in an occ_mini_module_t */
occ_status_t occ_mini_ir_emit_ptx30(const occ_mini_module_t* mod, char** out_ptx);

/* Native payload envelope parsers/validators for bring-up simulation mode */
occ_status_t occ_mini_parse_ptx_envelope(const char* text, size_t size, occ_mini_module_t* out_mod);
occ_status_t occ_mini_parse_stablehlo_envelope(const char* text, size_t size, occ_mini_module_t* out_mod);
occ_status_t occ_mini_parse_hlo_envelope(const char* text, size_t size, occ_mini_module_t* out_mod);
occ_status_t occ_mini_parse_ascend_c_envelope(const char* text, size_t size, occ_mini_module_t* out_mod);
occ_status_t occ_mini_parse_ascend_om_envelope(const char* text, size_t size, occ_mini_module_t* out_mod);

/* Shared p_next extension chain validator (cycle/depth-64 guard + required semantics) */
occ_status_t occ_plugin_validate_ext_chain(const occ_ext_header_t* p_next,
                                           const uint32_t* supported_types,
                                           size_t supported_count);

/* Shared fallback library table implementations */
const occ_math_linalg_v1_t*     occ_plugin_get_fallback_linalg_table(void);
const occ_comm_collective_v1_t* occ_plugin_get_fallback_collective_table(void);

#ifdef __cplusplus
}
#endif
#endif /* OCC_ACCEL_MINI_IR_H */
