#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  float *allocated;
  float *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} MemRef2D;

/*
 * This symbol comes from the generated AArch64 assembly file.
 * It contains:
 *   .text
 *   .global kernel0
 *   kernel0:
 *     .inst 0xD4500440
 *     ret
 *
 * The order is:
 *   x0 = ivs (input vector / activations)
 *   x1 = ims (input matrix / weights)
 *   x2 = ovs (output vector / destination)
 */
extern void kernel0(void *ivs, void *ims, void *ovs);

static void runtime_impl_ciface(const char *name, MemRef2D *C, MemRef2D *A, MemRef2D *B) {
  fprintf(stderr, "hit %s via Robust Fixed C-API\n", name);

  if (A && B && C) {
    int64_t actual_c_rows = A->sizes[0];
    int64_t actual_c_cols = B->sizes[1];

    fprintf(stderr, "  A (Input Token):  aligned_ptr=%p, size=(%ld,%ld)\n",
            (void*)A->aligned, (long)A->sizes[0], (long)A->sizes[1]);
    fprintf(stderr, "  B (Weight Matrix): aligned_ptr=%p, size=(%ld,%ld)\n",
            (void*)B->aligned, (long)B->sizes[0], (long)B->sizes[1]);
    fprintf(stderr, "  C (Output Alloc):  aligned_ptr=%p, size=(%ld,%ld)\n",
            (void*)C->aligned, (long)actual_c_rows, (long)actual_c_cols);

    /*
     * This is the important part:
     * actually call the generated stub so the custom opcode is fetched
     * from the instruction stream.
     *
     * Mapping:
     *   ivs = A->aligned
     *   ims = B->aligned
     *   ovs = C->aligned
     */
    kernel0((void *)A->aligned, (void *)B->aligned, (void *)C->aligned);

  } else {
    fprintf(stderr, "  Error: Received NULL MemRef pointer!\n");
  }

  fprintf(stderr, "returning successfully from %s\n", name);
  fflush(stderr);
}

#define DEFINE_C_WRAPPED_KERNEL(FN) \
  void _mlir_ciface_##FN(MemRef2D *C, MemRef2D *A, MemRef2D *B) { \
    runtime_impl_ciface(#FN, C, A, B); \
  }

DEFINE_C_WRAPPED_KERNEL(cimisa_runtime_kernel0_5)
DEFINE_C_WRAPPED_KERNEL(cimisa_runtime_kernel1_4)
DEFINE_C_WRAPPED_KERNEL(cimisa_runtime_kernel2_3)
DEFINE_C_WRAPPED_KERNEL(cimisa_runtime_kernel3_2)
DEFINE_C_WRAPPED_KERNEL(cimisa_runtime_kernel4_1)
DEFINE_C_WRAPPED_KERNEL(cimisa_runtime_kernel5_0)