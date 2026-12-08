#ifndef BASE_MATRIX_MACROS_HPP_
#define BASE_MATRIX_MACROS_HPP_

/* Use the original recursive structs for matrix operations and sparsity
   patterns, including NumPy functions. Where an arithmetic operation also
   provides a for-loop implementation, the for-loop option takes priority. */
// #define BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_

/* Uncomment if you want to use std::vector */
// #define BASE_MATRIX_USE_STD_VECTOR_

/* Uncomment if you want to use for loop iteration */
// #define BASE_MATRIX_USE_FOR_LOOP_OPERATION_

/* Uncomment if you want to use std::math */
// #define BASE_MATH_USE_STD_MATH_

#endif // BASE_MATRIX_MACROS_HPP_
