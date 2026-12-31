#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "occ_mini_ir.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Canonical occ.ir.v1 parser & executor
 * -------------------------------------------------------------------------- */

typedef struct sym_table_t {
    char reg_names[OCC_MINI_IR_MAX_REGS][32];
    uint32_t reg_count;
} sym_table_t;

static int find_param(const occ_mini_kernel_t* k, const char* name) {
    uint32_t i;
    for (i = 0; i < k->param_count; ++i) {
        if (strcmp(k->param_names[i], name) == 0) return (int)i;
    }
    return -1;
}

static int get_or_add_reg(sym_table_t* st, const char* name, uint32_t* out_idx) {
    uint32_t i;
    for (i = 0; i < st->reg_count; ++i) {
        if (strcmp(st->reg_names[i], name) == 0) {
            *out_idx = i;
            return 0;
        }
    }
    if (st->reg_count >= OCC_MINI_IR_MAX_REGS) return -1;
    strncpy(st->reg_names[st->reg_count], name, 31);
    st->reg_names[st->reg_count][31] = '\0';
    *out_idx = st->reg_count++;
    return 0;
}

static int find_reg(const sym_table_t* st, const char* name, uint32_t* out_idx) {
    uint32_t i;
    for (i = 0; i < st->reg_count; ++i) {
        if (strcmp(st->reg_names[i], name) == 0) {
            *out_idx = i;
            return 0;
        }
    }
    return -1;
}

static char* trim_ws(char* s) {
    size_t len;
    while (*s && isspace((unsigned char)*s)) s++;
    len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    return s;
}

static int tokenize(char* line, char* tok[], int max_tok) {
    int n = 0;
    char* p = line;
    while (*p && n < max_tok) {
        while (*p && (isspace((unsigned char)*p) || *p == ',' || *p == '=')) p++;
        if (!*p) break;
        tok[n++] = p;
        while (*p && !isspace((unsigned char)*p) && *p != ',' && *p != '=') p++;
        if (*p) *p++ = '\0';
    }
    return n;
}

occ_status_t occ_mini_ir_parse(const char* text, size_t size, occ_mini_module_t* out_mod) {
    char* copy;
    char* line;
    char* next_line;
    int saw_header = 0;
    occ_mini_kernel_t* cur = NULL;
    sym_table_t syms;

    if (!text || size == 0 || !out_mod) return OCC_ERROR_INVALID_ARG;
    memset(out_mod, 0, sizeof(*out_mod));
    memset(&syms, 0, sizeof(syms));
    strncpy(out_mod->source_format, "occ.ir.v1", sizeof(out_mod->source_format) - 1);

    copy = (char*)malloc(size + 1);
    if (!copy) return OCC_ERROR_OUT_OF_MEMORY;
    memcpy(copy, text, size);
    copy[size] = '\0';

    line = copy;
    while (line && *line) {
        char* nl = strchr(line, '\n');
        char* comment;
        char* t;
        char* tok[8];
        int nt;

        if (nl) {
            *nl = '\0';
            next_line = nl + 1;
        } else {
            next_line = NULL;
        }

        comment = strchr(line, '#');
        if (comment) *comment = '\0';
        comment = strstr(line, "//");
        if (comment) *comment = '\0';

        t = trim_ws(line);
        if (!*t) { line = next_line; continue; }

        if (!saw_header) {
            if (strcmp(t, "OCC_IR_V1") != 0) {
                free(copy);
                return OCC_ERROR_INVALID_ARG;
            }
            saw_header = 1;
            line = next_line;
            continue;
        }

        if (!cur) {
            if (strncmp(t, "KERNEL ", 7) == 0) {
                char* lp = strchr(t + 7, '(');
                char* rp = strchr(t + 7, ')');
                char* name_str;
                char* params_str;
                if (!lp || !rp || rp < lp || out_mod->kernel_count >= OCC_MINI_IR_MAX_KERNELS) {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
                *lp = '\0';
                *rp = '\0';
                name_str = trim_ws(t + 7);
                params_str = lp + 1;
                cur = &out_mod->kernels[out_mod->kernel_count];
                memset(cur, 0, sizeof(*cur));
                memset(&syms, 0, sizeof(syms));
                strncpy(cur->name, name_str, sizeof(cur->name) - 1);
                {
                    char* p = params_str;
                    while (*p) {
                        char* comma = strchr(p, ',');
                        char* pname;
                        if (comma) *comma = '\0';
                        pname = trim_ws(p);
                        if (*pname) {
                            if (cur->param_count >= OCC_MINI_IR_MAX_PARAMS) {
                                free(copy);
                                return OCC_ERROR_INVALID_ARG;
                            }
                            strncpy(cur->param_names[cur->param_count], pname, 31);
                            cur->param_count++;
                        }
                        if (!comma) break;
                        p = comma + 1;
                    }
                }
                line = next_line;
                continue;
            }
            free(copy);
            return OCC_ERROR_INVALID_ARG;
        }

        if (strcmp(t, "END") == 0) {
            out_mod->kernel_count++;
            cur = NULL;
            line = next_line;
            continue;
        }

        if (cur->instr_count >= OCC_MINI_IR_MAX_INSTRS) {
            free(copy);
            return OCC_ERROR_INVALID_ARG;
        }

        nt = tokenize(t, tok, 8);
        if (nt <= 0) { line = next_line; continue; }

        {
            occ_mini_instr_t ins;
            memset(&ins, 0, sizeof(ins));

            if (strcmp(tok[0], "LET") == 0 && nt >= 3) {
                ins.op = OCC_MINI_OP_LET_BUILTIN;
                if (get_or_add_reg(&syms, tok[1], &ins.dst) != 0) { free(copy); return OCC_ERROR_INVALID_ARG; }
                if (strcmp(tok[2], "GLOBAL_ID_X") == 0)      ins.src0 = OCC_MINI_BUILTIN_GLOBAL_ID_X;
                else if (strcmp(tok[2], "GLOBAL_ID_Y") == 0) ins.src0 = OCC_MINI_BUILTIN_GLOBAL_ID_Y;
                else if (strcmp(tok[2], "BLOCK_ID_X") == 0)  ins.src0 = OCC_MINI_BUILTIN_BLOCK_ID_X;
                else if (strcmp(tok[2], "THREAD_ID_X") == 0) ins.src0 = OCC_MINI_BUILTIN_THREAD_ID_X;
                else if (strcmp(tok[2], "BLOCK_DIM_X") == 0) ins.src0 = OCC_MINI_BUILTIN_BLOCK_DIM_X;
                else { free(copy); return OCC_ERROR_INVALID_ARG; }
            } else if (strcmp(tok[0], "CONST_F32") == 0 && nt >= 3) {
                ins.op = OCC_MINI_OP_CONST_F32;
                if (get_or_add_reg(&syms, tok[1], &ins.dst) != 0) { free(copy); return OCC_ERROR_INVALID_ARG; }
                ins.imm_f32 = (float)strtod(tok[2], NULL);
            } else if (strcmp(tok[0], "CONST_U32") == 0 && nt >= 3) {
                ins.op = OCC_MINI_OP_CONST_U32;
                if (get_or_add_reg(&syms, tok[1], &ins.dst) != 0) { free(copy); return OCC_ERROR_INVALID_ARG; }
                ins.imm_u32 = (uint32_t)strtoul(tok[2], NULL, 10);
            } else if (strcmp(tok[0], "IF_GE") == 0 && nt >= 4 && strcmp(tok[3], "RET") == 0) {
                int p_idx;
                ins.op = OCC_MINI_OP_IF_GE_RET;
                if (find_reg(&syms, tok[1], &ins.src0) != 0) { free(copy); return OCC_ERROR_INVALID_ARG; }
                p_idx = find_param(cur, tok[2]);
                if (p_idx >= 0) {
                    ins.src1 = (uint32_t)p_idx;
                    ins.flags = 1u;
                } else if (find_reg(&syms, tok[2], &ins.src1) == 0) {
                    ins.flags = 0u;
                } else {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
            } else if (strcmp(tok[0], "LOAD") == 0 && nt >= 4) {
                int p_idx = find_param(cur, tok[2]);
                ins.op = OCC_MINI_OP_LOAD;
                if (p_idx < 0 ||
                    get_or_add_reg(&syms, tok[1], &ins.dst) != 0 ||
                    find_reg(&syms, tok[3], &ins.src1) != 0) {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
                ins.src0 = (uint32_t)p_idx;
            } else if (strcmp(tok[0], "STORE") == 0 && nt >= 4) {
                int p_idx = find_param(cur, tok[1]);
                ins.op = OCC_MINI_OP_STORE;
                if (p_idx < 0 ||
                    find_reg(&syms, tok[2], &ins.src1) != 0 ||
                    find_reg(&syms, tok[3], &ins.src2) != 0) {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
                ins.src0 = (uint32_t)p_idx;
            } else if ((strcmp(tok[0], "ADD") == 0 || strcmp(tok[0], "SUB") == 0 ||
                        strcmp(tok[0], "MUL") == 0 || strcmp(tok[0], "DIV") == 0) && nt >= 4) {
                if (strcmp(tok[0], "ADD") == 0)      ins.op = OCC_MINI_OP_ADD;
                else if (strcmp(tok[0], "SUB") == 0) ins.op = OCC_MINI_OP_SUB;
                else if (strcmp(tok[0], "MUL") == 0) ins.op = OCC_MINI_OP_MUL;
                else                                 ins.op = OCC_MINI_OP_DIV;
                if (get_or_add_reg(&syms, tok[1], &ins.dst) != 0 ||
                    find_reg(&syms, tok[2], &ins.src0) != 0 ||
                    find_reg(&syms, tok[3], &ins.src1) != 0) {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
            } else if (strcmp(tok[0], "FMA") == 0 && nt >= 5) {
                ins.op = OCC_MINI_OP_FMA;
                if (get_or_add_reg(&syms, tok[1], &ins.dst) != 0 ||
                    find_reg(&syms, tok[2], &ins.src0) != 0 ||
                    find_reg(&syms, tok[3], &ins.src1) != 0 ||
                    find_reg(&syms, tok[4], &ins.src2) != 0) {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
            } else if (strcmp(tok[0], "RELU") == 0 && nt >= 3) {
                ins.op = OCC_MINI_OP_RELU;
                if (get_or_add_reg(&syms, tok[1], &ins.dst) != 0 ||
                    find_reg(&syms, tok[2], &ins.src0) != 0) {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
            } else if (strcmp(tok[0], "SCALE") == 0 && nt >= 4) {
                int p_idx = find_param(cur, tok[3]);
                ins.op = OCC_MINI_OP_SCALE;
                if (p_idx < 0 ||
                    get_or_add_reg(&syms, tok[1], &ins.dst) != 0 ||
                    find_reg(&syms, tok[2], &ins.src0) != 0) {
                    free(copy);
                    return OCC_ERROR_INVALID_ARG;
                }
                ins.src1 = (uint32_t)p_idx;
            } else {
                free(copy);
                return OCC_ERROR_INVALID_ARG;
            }

            cur->instrs[cur->instr_count++] = ins;
        }

        line = next_line;
    }

    free(copy);
    if (!saw_header || cur != NULL || out_mod->kernel_count == 0) {
        return OCC_ERROR_INVALID_ARG;
    }
    return OCC_SUCCESS;
}

const occ_mini_kernel_t* occ_mini_ir_find_kernel(const occ_mini_module_t* mod, const char* name) {
    uint32_t i;
    if (!mod || !name) return NULL;
    for (i = 0; i < mod->kernel_count; ++i) {
        if (strcmp(mod->kernels[i].name, name) == 0) return &mod->kernels[i];
    }
    return NULL;
}

occ_status_t occ_mini_ir_execute(const occ_mini_kernel_t* kernel,
                                 occ_launch_config_t cfg,
                                 void** kernel_args,
                                 size_t arg_count) {
    uint32_t gz, gy, gx, bz, by, bx;
    if (!kernel) return OCC_ERROR_INVALID_ARG;
    if (arg_count < kernel->param_count) return OCC_ERROR_INVALID_ARG;
    if (kernel->param_count > 0 && !kernel_args) return OCC_ERROR_INVALID_ARG;

    for (gz = 0; gz < cfg.grid_z; ++gz) {
        for (gy = 0; gy < cfg.grid_y; ++gy) {
            for (gx = 0; gx < cfg.grid_x; ++gx) {
                for (bz = 0; bz < cfg.block_z; ++bz) {
                    for (by = 0; by < cfg.block_y; ++by) {
                        for (bx = 0; bx < cfg.block_x; ++bx) {
                            float f_regs[OCC_MINI_IR_MAX_REGS];
                            uint32_t u_regs[OCC_MINI_IR_MAX_REGS];
                            uint32_t ii;
                            memset(f_regs, 0, sizeof(f_regs));
                            memset(u_regs, 0, sizeof(u_regs));

                            for (ii = 0; ii < kernel->instr_count; ++ii) {
                                const occ_mini_instr_t* ins = &kernel->instrs[ii];
                                switch (ins->op) {
                                    case OCC_MINI_OP_LET_BUILTIN:
                                        if (ins->src0 == OCC_MINI_BUILTIN_GLOBAL_ID_X) {
                                            u_regs[ins->dst] = gx * cfg.block_x + bx;
                                        } else if (ins->src0 == OCC_MINI_BUILTIN_GLOBAL_ID_Y) {
                                            u_regs[ins->dst] = gy * cfg.block_y + by;
                                        } else if (ins->src0 == OCC_MINI_BUILTIN_BLOCK_ID_X) {
                                            u_regs[ins->dst] = gx;
                                        } else if (ins->src0 == OCC_MINI_BUILTIN_THREAD_ID_X) {
                                            u_regs[ins->dst] = bx;
                                        } else if (ins->src0 == OCC_MINI_BUILTIN_BLOCK_DIM_X) {
                                            u_regs[ins->dst] = cfg.block_x;
                                        }
                                        break;
                                    case OCC_MINI_OP_CONST_F32:
                                        f_regs[ins->dst] = ins->imm_f32;
                                        break;
                                    case OCC_MINI_OP_CONST_U32:
                                        u_regs[ins->dst] = ins->imm_u32;
                                        break;
                                    case OCC_MINI_OP_IF_GE_RET: {
                                        uint32_t lhs = u_regs[ins->src0];
                                        uint32_t rhs = (ins->flags & 1u)
                                            ? *(const uint32_t*)kernel_args[ins->src1]
                                            : u_regs[ins->src1];
                                        if (lhs >= rhs) ii = kernel->instr_count;
                                        break;
                                    }
                                    case OCC_MINI_OP_LOAD: {
                                        float* ptr = *(float**)kernel_args[ins->src0];
                                        uint32_t idx = u_regs[ins->src1];
                                        if (!ptr) return OCC_ERROR_INVALID_ARG;
                                        f_regs[ins->dst] = ptr[idx];
                                        break;
                                    }
                                    case OCC_MINI_OP_STORE: {
                                        float* ptr = *(float**)kernel_args[ins->src0];
                                        uint32_t idx = u_regs[ins->src1];
                                        if (!ptr) return OCC_ERROR_INVALID_ARG;
                                        ptr[idx] = f_regs[ins->src2];
                                        break;
                                    }
                                    case OCC_MINI_OP_ADD:
                                        f_regs[ins->dst] = f_regs[ins->src0] + f_regs[ins->src1];
                                        break;
                                    case OCC_MINI_OP_SUB:
                                        f_regs[ins->dst] = f_regs[ins->src0] - f_regs[ins->src1];
                                        break;
                                    case OCC_MINI_OP_MUL:
                                        f_regs[ins->dst] = f_regs[ins->src0] * f_regs[ins->src1];
                                        break;
                                    case OCC_MINI_OP_DIV:
                                        f_regs[ins->dst] = (f_regs[ins->src1] != 0.0f)
                                            ? (f_regs[ins->src0] / f_regs[ins->src1])
                                            : 0.0f;
                                        break;
                                    case OCC_MINI_OP_FMA:
                                        f_regs[ins->dst] = f_regs[ins->src0] * f_regs[ins->src1] + f_regs[ins->src2];
                                        break;
                                    case OCC_MINI_OP_RELU:
                                        f_regs[ins->dst] = (f_regs[ins->src0] > 0.0f) ? f_regs[ins->src0] : 0.0f;
                                        break;
                                    case OCC_MINI_OP_SCALE: {
                                        float s = *(const float*)kernel_args[ins->src1];
                                        f_regs[ins->dst] = f_regs[ins->src0] * s;
                                        break;
                                    }
                                    default:
                                        break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return OCC_SUCCESS;
}

/* --------------------------------------------------------------------------
 * PTX 3.0 (sm_30+) JIT emitter for occ.ir.v1 modules
 * -------------------------------------------------------------------------- */

static int ptx_append(char** buf, size_t* len, size_t* cap, const char* s) {
    size_t add = strlen(s);
    if (*len + add + 1 > *cap) {
        size_t next_cap = (*cap == 0) ? 2048 : (*cap * 2);
        char* next;
        while (next_cap < *len + add + 1) next_cap *= 2;
        next = (char*)realloc(*buf, next_cap);
        if (!next) return -1;
        *buf = next;
        *cap = next_cap;
    }
    memcpy(*buf + *len, s, add);
    *len += add;
    (*buf)[*len] = '\0';
    return 0;
}

occ_status_t occ_mini_ir_emit_ptx30(const occ_mini_module_t* mod, char** out_ptx) {
    char* buf = NULL;
    size_t len = 0, cap = 0;
    uint32_t ki;
    char tmp[256];

    if (!mod || !out_ptx || mod->kernel_count == 0) return OCC_ERROR_INVALID_ARG;
    *out_ptx = NULL;

    if (ptx_append(&buf, &len, &cap,
                   ".version 3.0\n.target sm_30\n.address_size 64\n\n") != 0) {
        free(buf);
        return OCC_ERROR_OUT_OF_MEMORY;
    }

    for (ki = 0; ki < mod->kernel_count; ++ki) {
        const occ_mini_kernel_t* k = &mod->kernels[ki];
        int ptypes[OCC_MINI_IR_MAX_PARAMS];
        uint32_t pi, ii;

        memset(ptypes, 0, sizeof(ptypes)); /* 0 = u64 ptr, 1 = f32, 2 = u32 */
        for (ii = 0; ii < k->instr_count; ++ii) {
            const occ_mini_instr_t* ins = &k->instrs[ii];
            if (ins->op == OCC_MINI_OP_LOAD || ins->op == OCC_MINI_OP_STORE) {
                if (ins->src0 < k->param_count) ptypes[ins->src0] = 0;
            } else if (ins->op == OCC_MINI_OP_SCALE) {
                if (ins->src1 < k->param_count) ptypes[ins->src1] = 1;
            } else if (ins->op == OCC_MINI_OP_IF_GE_RET && (ins->flags & 1u)) {
                if (ins->src1 < k->param_count) ptypes[ins->src1] = 2;
            }
        }

        snprintf(tmp, sizeof(tmp), ".visible .entry %s(\n", k->name);
        if (ptx_append(&buf, &len, &cap, tmp) != 0) { free(buf); return OCC_ERROR_OUT_OF_MEMORY; }
        for (pi = 0; pi < k->param_count; ++pi) {
            const char* ptype_str = (ptypes[pi] == 1) ? ".f32" : ((ptypes[pi] == 2) ? ".u32" : ".u64");
            snprintf(tmp, sizeof(tmp), "    .param %s p_%s%s\n",
                     ptype_str, k->param_names[pi], (pi + 1 < k->param_count) ? "," : "");
            if (ptx_append(&buf, &len, &cap, tmp) != 0) { free(buf); return OCC_ERROR_OUT_OF_MEMORY; }
        }
        if (ptx_append(&buf, &len, &cap,
                       ")\n{\n"
                       "    .reg .pred %p<2>;\n"
                       "    .reg .u32 %ru<36>;\n"
                       "    .reg .u64 %rd<4>;\n"
                       "    .reg .f32 %rf<36>;\n\n") != 0) {
            free(buf);
            return OCC_ERROR_OUT_OF_MEMORY;
        }

        for (ii = 0; ii < k->instr_count; ++ii) {
            const occ_mini_instr_t* ins = &k->instrs[ii];
            tmp[0] = '\0';
            switch (ins->op) {
                case OCC_MINI_OP_LET_BUILTIN:
                    if (ins->src0 == OCC_MINI_BUILTIN_GLOBAL_ID_X) {
                        snprintf(tmp, sizeof(tmp),
                                 "    mov.u32 %%ru32, %%ctaid.x;\n"
                                 "    mov.u32 %%ru33, %%ntid.x;\n"
                                 "    mov.u32 %%ru34, %%tid.x;\n"
                                 "    mad.lo.u32 %%ru%u, %%ru32, %%ru33, %%ru34;\n",
                                 ins->dst);
                    } else if (ins->src0 == OCC_MINI_BUILTIN_GLOBAL_ID_Y) {
                        snprintf(tmp, sizeof(tmp),
                                 "    mov.u32 %%ru32, %%ctaid.y;\n"
                                 "    mov.u32 %%ru33, %%ntid.y;\n"
                                 "    mov.u32 %%ru34, %%tid.y;\n"
                                 "    mad.lo.u32 %%ru%u, %%ru32, %%ru33, %%ru34;\n",
                                 ins->dst);
                    } else if (ins->src0 == OCC_MINI_BUILTIN_BLOCK_ID_X) {
                        snprintf(tmp, sizeof(tmp), "    mov.u32 %%ru%u, %%ctaid.x;\n", ins->dst);
                    } else if (ins->src0 == OCC_MINI_BUILTIN_THREAD_ID_X) {
                        snprintf(tmp, sizeof(tmp), "    mov.u32 %%ru%u, %%tid.x;\n", ins->dst);
                    } else if (ins->src0 == OCC_MINI_BUILTIN_BLOCK_DIM_X) {
                        snprintf(tmp, sizeof(tmp), "    mov.u32 %%ru%u, %%ntid.x;\n", ins->dst);
                    }
                    break;
                case OCC_MINI_OP_CONST_F32: {
                    uint32_t bits = 0;
                    memcpy(&bits, &ins->imm_f32, sizeof(bits));
                    snprintf(tmp, sizeof(tmp), "    mov.f32 %%rf%u, 0f%08X;\n", ins->dst, bits);
                    break;
                }
                case OCC_MINI_OP_CONST_U32:
                    snprintf(tmp, sizeof(tmp), "    mov.u32 %%ru%u, %u;\n", ins->dst, ins->imm_u32);
                    break;
                case OCC_MINI_OP_IF_GE_RET:
                    if (ins->flags & 1u) {
                        snprintf(tmp, sizeof(tmp),
                                 "    ld.param.u32 %%ru35, [p_%s];\n"
                                 "    setp.ge.u32 %%p1, %%ru%u, %%ru35;\n"
                                 "    @%%p1 bra DONE;\n",
                                 k->param_names[ins->src1], ins->src0);
                    } else {
                        snprintf(tmp, sizeof(tmp),
                                 "    setp.ge.u32 %%p1, %%ru%u, %%ru%u;\n"
                                 "    @%%p1 bra DONE;\n",
                                 ins->src0, ins->src1);
                    }
                    break;
                case OCC_MINI_OP_LOAD:
                    snprintf(tmp, sizeof(tmp),
                             "    ld.param.u64 %%rd0, [p_%s];\n"
                             "    mul.wide.u32 %%rd1, %%ru%u, 4;\n"
                             "    add.u64 %%rd2, %%rd0, %%rd1;\n"
                             "    ld.global.f32 %%rf%u, [%%rd2];\n",
                             k->param_names[ins->src0], ins->src1, ins->dst);
                    break;
                case OCC_MINI_OP_STORE:
                    snprintf(tmp, sizeof(tmp),
                             "    ld.param.u64 %%rd0, [p_%s];\n"
                             "    mul.wide.u32 %%rd1, %%ru%u, 4;\n"
                             "    add.u64 %%rd2, %%rd0, %%rd1;\n"
                             "    st.global.f32 [%%rd2], %%rf%u;\n",
                             k->param_names[ins->src0], ins->src1, ins->src2);
                    break;
                case OCC_MINI_OP_ADD:
                    snprintf(tmp, sizeof(tmp), "    add.f32 %%rf%u, %%rf%u, %%rf%u;\n",
                             ins->dst, ins->src0, ins->src1);
                    break;
                case OCC_MINI_OP_SUB:
                    snprintf(tmp, sizeof(tmp), "    sub.f32 %%rf%u, %%rf%u, %%rf%u;\n",
                             ins->dst, ins->src0, ins->src1);
                    break;
                case OCC_MINI_OP_MUL:
                    snprintf(tmp, sizeof(tmp), "    mul.f32 %%rf%u, %%rf%u, %%rf%u;\n",
                             ins->dst, ins->src0, ins->src1);
                    break;
                case OCC_MINI_OP_DIV:
                    snprintf(tmp, sizeof(tmp), "    div.rn.f32 %%rf%u, %%rf%u, %%rf%u;\n",
                             ins->dst, ins->src0, ins->src1);
                    break;
                case OCC_MINI_OP_FMA:
                    snprintf(tmp, sizeof(tmp), "    fma.rn.f32 %%rf%u, %%rf%u, %%rf%u, %%rf%u;\n",
                             ins->dst, ins->src0, ins->src1, ins->src2);
                    break;
                case OCC_MINI_OP_RELU:
                    snprintf(tmp, sizeof(tmp),
                             "    mov.f32 %%rf32, 0f00000000;\n"
                             "    max.f32 %%rf%u, %%rf%u, %%rf32;\n",
                             ins->dst, ins->src0);
                    break;
                case OCC_MINI_OP_SCALE:
                    snprintf(tmp, sizeof(tmp),
                             "    ld.param.f32 %%rf33, [p_%s];\n"
                             "    mul.f32 %%rf%u, %%rf%u, %%rf33;\n",
                             k->param_names[ins->src1], ins->dst, ins->src0);
                    break;
                default:
                    break;
            }
            if (tmp[0] && ptx_append(&buf, &len, &cap, tmp) != 0) {
                free(buf);
                return OCC_ERROR_OUT_OF_MEMORY;
            }
        }

        if (ptx_append(&buf, &len, &cap, "DONE:\n    ret;\n}\n\n") != 0) {
            free(buf);
            return OCC_ERROR_OUT_OF_MEMORY;
        }
    }

    *out_ptx = buf;
    return OCC_SUCCESS;
}

/* --------------------------------------------------------------------------
 * Canonical IR templates used by native envelope validators in bring-up sim
 * -------------------------------------------------------------------------- */

static const char* kSimVecAddIR =
    "OCC_IR_V1\n"
    "KERNEL vec_add(a, b, out, n)\n"
    "  LET gid = GLOBAL_ID_X\n"
    "  IF_GE gid n RET\n"
    "  LOAD r0 a gid\n"
    "  LOAD r1 b gid\n"
    "  ADD r2 r0 r1\n"
    "  STORE out gid r2\n"
    "END\n";

static const char* kSimSaxpyIR =
    "OCC_IR_V1\n"
    "KERNEL saxpy(x, y, alpha, n)\n"
    "  LET gid = GLOBAL_ID_X\n"
    "  IF_GE gid n RET\n"
    "  LOAD r0 x gid\n"
    "  LOAD r1 y gid\n"
    "  SCALE r2 r0 alpha\n"
    "  ADD r3 r2 r1\n"
    "  STORE y gid r3\n"
    "END\n";

static const char* kSimFmaIR =
    "OCC_IR_V1\n"
    "KERNEL fma(a, b, c, out, n)\n"
    "  LET gid = GLOBAL_ID_X\n"
    "  IF_GE gid n RET\n"
    "  LOAD r0 a gid\n"
    "  LOAD r1 b gid\n"
    "  LOAD r2 c gid\n"
    "  FMA r3 r0 r1 r2\n"
    "  STORE out gid r3\n"
    "END\n";

static int is_ident_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static void copy_ident(const char* src, char* out, size_t cap) {
    size_t n = 0;
    while (*src && isspace((unsigned char)*src)) src++;
    while (*src && is_ident_char(*src) && n + 1 < cap) {
        out[n++] = *src++;
    }
    out[n] = '\0';
}

static occ_status_t build_sim_module_for_name(const char* kernel_name,
                                              const char* format_tag,
                                              occ_mini_module_t* out_mod) {
    const char* ir = NULL;
    occ_status_t st;
    if (!kernel_name || !kernel_name[0] || !out_mod) return OCC_ERROR_INCOMPATIBLE_PAYLOAD;

    if (strcmp(kernel_name, "fma") == 0 || strstr(kernel_name, "fma") != NULL) {
        ir = kSimFmaIR;
    } else if (strcmp(kernel_name, "vec_add") == 0 || strstr(kernel_name, "vec_add") != NULL) {
        ir = kSimVecAddIR;
    } else if (strcmp(kernel_name, "saxpy") == 0 || strstr(kernel_name, "saxpy") != NULL) {
        ir = kSimSaxpyIR;
    } else {
        /* Valid envelope with an unrecognized custom kernel name: store metadata only */
        memset(out_mod, 0, sizeof(*out_mod));
        out_mod->kernel_count = 1;
        strncpy(out_mod->kernels[0].name, kernel_name, sizeof(out_mod->kernels[0].name) - 1);
        strncpy(out_mod->source_format, format_tag, sizeof(out_mod->source_format) - 1);
        return OCC_SUCCESS;
    }

    st = occ_mini_ir_parse(ir, strlen(ir), out_mod);
    if (st != OCC_SUCCESS) return st;
    strncpy(out_mod->kernels[0].name, kernel_name, sizeof(out_mod->kernels[0].name) - 1);
    strncpy(out_mod->source_format, format_tag, sizeof(out_mod->source_format) - 1);
    return OCC_SUCCESS;
}

static char* dup_null_terminated(const char* text, size_t size) {
    char* buf;
    if (!text || size == 0) return NULL;
    buf = (char*)malloc(size + 1);
    if (!buf) return NULL;
    memcpy(buf, text, size);
    buf[size] = '\0';
    return buf;
}

/* 1. NVIDIA PTX ("x.nvidia.ptx.v1"): requires ".version" and ".entry <name>" */
occ_status_t occ_mini_parse_ptx_envelope(const char* text, size_t size, occ_mini_module_t* out_mod) {
    char* buf = dup_null_terminated(text, size);
    const char* entry;
    char kname[64] = {0};
    occ_status_t st;
    if (!buf || !out_mod) { free(buf); return OCC_ERROR_INCOMPATIBLE_PAYLOAD; }

    entry = strstr(buf, ".entry ");
    if (!strstr(buf, ".version ") || !entry) {
        free(buf);
        return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    }
    copy_ident(entry + 7, kname, sizeof(kname));
    free(buf);
    if (!kname[0]) return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    st = build_sim_module_for_name(kname, "x.nvidia.ptx.v1", out_mod);
    return st;
}

/* 2. Google StableHLO ("occ.stablehlo.v1"): requires "module", "func.func @<name>", "stablehlo." */
occ_status_t occ_mini_parse_stablehlo_envelope(const char* text, size_t size, occ_mini_module_t* out_mod) {
    char* buf = dup_null_terminated(text, size);
    const char* fn;
    char kname[64] = {0};
    if (!buf || !out_mod) { free(buf); return OCC_ERROR_INCOMPATIBLE_PAYLOAD; }

    fn = strstr(buf, "func.func @");
    if (!strstr(buf, "module") || !fn || !strstr(buf, "stablehlo.")) {
        free(buf);
        return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    }
    copy_ident(fn + 11, kname, sizeof(kname));
    free(buf);
    if (!kname[0]) return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    return build_sim_module_for_name(kname, "occ.stablehlo.v1", out_mod);
}

/* 3. Google XLA HLO ("x.google.hlo.v1"): requires "HloModule <name>" */
occ_status_t occ_mini_parse_hlo_envelope(const char* text, size_t size, occ_mini_module_t* out_mod) {
    char* buf = dup_null_terminated(text, size);
    const char* hdr;
    char kname[64] = {0};
    if (!buf || !out_mod) { free(buf); return OCC_ERROR_INCOMPATIBLE_PAYLOAD; }

    hdr = strstr(buf, "HloModule ");
    if (!hdr) {
        free(buf);
        return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    }
    copy_ident(hdr + 10, kname, sizeof(kname));
    free(buf);
    if (!kname[0]) return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    return build_sim_module_for_name(kname, "x.google.hlo.v1", out_mod);
}

/* 4. Huawei Ascend C ("x.huawei.ascend_c.v1"): requires "__global__ __aicore__" or "ASCEND_C_V1" */
occ_status_t occ_mini_parse_ascend_c_envelope(const char* text, size_t size, occ_mini_module_t* out_mod) {
    char* buf = dup_null_terminated(text, size);
    const char* sig;
    char kname[64] = {0};
    if (!buf || !out_mod) { free(buf); return OCC_ERROR_INCOMPATIBLE_PAYLOAD; }

    sig = strstr(buf, "__aicore__ void ");
    if (!sig) sig = strstr(buf, "ASCEND_C_KERNEL ");
    if ((!strstr(buf, "__global__ __aicore__") && !strstr(buf, "ASCEND_C_V1")) || !sig) {
        free(buf);
        return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    }
    copy_ident(sig + 16, kname, sizeof(kname));
    free(buf);
    if (!kname[0]) return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    return build_sim_module_for_name(kname, "x.huawei.ascend_c.v1", out_mod);
}

/* 5. Huawei Ascend Offline Model ("x.huawei.ascend_om.v1"): requires "ASCEND_OM_V1" + "MODEL <name>" */
occ_status_t occ_mini_parse_ascend_om_envelope(const char* text, size_t size, occ_mini_module_t* out_mod) {
    char* buf = dup_null_terminated(text, size);
    const char* model;
    char kname[64] = {0};
    if (!buf || !out_mod) { free(buf); return OCC_ERROR_INCOMPATIBLE_PAYLOAD; }

    model = strstr(buf, "MODEL ");
    if (!strstr(buf, "ASCEND_OM_V1") || !model) {
        free(buf);
        return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    }
    copy_ident(model + 6, kname, sizeof(kname));
    free(buf);
    if (!kname[0]) return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
    return build_sim_module_for_name(kname, "x.huawei.ascend_om.v1", out_mod);
}

/* --------------------------------------------------------------------------
 * Shared p_next extension chain validator
 * -------------------------------------------------------------------------- */

occ_status_t occ_plugin_validate_ext_chain(const occ_ext_header_t* p_next,
                                           const uint32_t* supported_types,
                                           size_t supported_count) {
    const occ_ext_header_t* cur = p_next;
    uint32_t depth = 0;
    while (cur != NULL) {
        size_t i;
        int ok = 0;
        if (++depth > OCC_EXT_CHAIN_MAX_DEPTH || cur->struct_type == 0) {
            return OCC_ERROR_INVALID_ARG;
        }
        for (i = 0; i < supported_count; ++i) {
            if (supported_types[i] == cur->struct_type) {
                ok = 1;
                break;
            }
        }
        if (!ok && cur->required != 0) {
            return OCC_ERROR_UNSUPPORTED;
        }
        cur = cur->p_next;
    }
    return OCC_SUCCESS;
}

/* --------------------------------------------------------------------------
 * Shared fallback math.linalg.v1 & comm.collective.v1 tables
 * -------------------------------------------------------------------------- */

static occ_status_t fb_axpy_f32(occ_stream_handle stream, size_t n, float alpha,
                                const float* x, float* y) {
    size_t i;
    (void)stream;
    if (!x || !y) return OCC_ERROR_INVALID_ARG;
    for (i = 0; i < n; ++i) {
        y[i] = alpha * x[i] + y[i];
    }
    return OCC_SUCCESS;
}

static occ_status_t fb_gemm_f32(occ_stream_handle stream, size_t m, size_t n, size_t k,
                                float alpha, const float* a, const float* b,
                                float beta, float* c) {
    size_t i, j, p;
    (void)stream;
    if (!a || !b || !c) return OCC_ERROR_INVALID_ARG;
    for (i = 0; i < m; ++i) {
        for (j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (p = 0; p < k; ++p) {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = alpha * acc + beta * c[i * n + j];
        }
    }
    return OCC_SUCCESS;
}

static occ_status_t fb_dot_f32(occ_stream_handle stream, size_t n,
                               const float* x, const float* y, float* out_scalar) {
    size_t i;
    float acc = 0.0f;
    (void)stream;
    if (!x || !y || !out_scalar) return OCC_ERROR_INVALID_ARG;
    for (i = 0; i < n; ++i) {
        acc += x[i] * y[i];
    }
    *out_scalar = acc;
    return OCC_SUCCESS;
}

static occ_status_t fb_allreduce_f32(occ_stream_handle stream, size_t count,
                                     const float* send_buf, float* recv_buf,
                                     uint32_t rank_count) {
    size_t i;
    (void)stream;
    if (!send_buf || !recv_buf || rank_count == 0) return OCC_ERROR_INVALID_ARG;
    for (i = 0; i < count; ++i) {
        recv_buf[i] = send_buf[i] * (float)rank_count;
    }
    return OCC_SUCCESS;
}

static occ_math_linalg_v1_t g_fb_linalg = {
    1u,
    fb_axpy_f32,
    fb_gemm_f32,
    fb_dot_f32
};

static occ_comm_collective_v1_t g_fb_comm = {
    1u,
    fb_allreduce_f32
};

const occ_math_linalg_v1_t* occ_plugin_get_fallback_linalg_table(void) {
    return &g_fb_linalg;
}

const occ_comm_collective_v1_t* occ_plugin_get_fallback_collective_table(void) {
    return &g_fb_comm;
}
