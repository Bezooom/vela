cmake_minimum_required(VERSION 3.20)
project(vela CXX)

option(VELA_CUDA "Build the CUDA-enabled daemon" OFF)
option(VELA_TSAN "Build with ThreadSanitizer" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(VELA_TSAN)
  add_compile_options(-fsanitize=thread -g -O1 -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()

enable_testing()
add_executable(test_pager tests/test_pager.cpp)
target_include_directories(test_pager PRIVATE src)
add_test(NAME pager COMMAND test_pager)
add_executable(test_gguf tests/test_gguf.cpp)
target_include_directories(test_gguf PRIVATE src)
add_test(NAME gguf COMMAND test_gguf)
add_executable(test_arena tests/test_arena.cpp)
target_include_directories(test_arena PRIVATE src)
add_test(NAME arena COMMAND test_arena)
add_executable(test_uring tests/test_uring.cpp src/vela/uring.cpp)
target_include_directories(test_uring PRIVATE src)
add_test(NAME uring COMMAND test_uring)
add_executable(test_encoder tests/test_encoder.cpp)
target_include_directories(test_encoder PRIVATE src)
add_test(NAME encoder COMMAND test_encoder $<TARGET_FILE:vela>)

add_executable(velad src/velad/main.cpp src/vela/cuda_pool_stub.cpp src/vela/uring.cpp)
target_include_directories(velad PRIVATE src)
target_link_libraries(velad PRIVATE pthread)

add_executable(vela src/vela/main.cpp)
target_include_directories(vela PRIVATE src)


add_executable(test_socket tests/test_socket.cpp)
target_include_directories(test_socket PRIVATE src)
add_test(NAME socket COMMAND test_socket)
set_tests_properties(socket PROPERTIES ENVIRONMENT "VELAD_BIN=$<TARGET_FILE:velad>")
add_executable(test_touch tests/test_touch.cpp)
target_include_directories(test_touch PRIVATE src)
add_test(NAME touch COMMAND test_touch)
set_tests_properties(touch PROPERTIES ENVIRONMENT "VELAD_BIN=$<TARGET_FILE:velad>;VELA_BIN=$<TARGET_FILE:vela>")
add_executable(test_fill_proto tests/test_fill_proto.cpp)
target_include_directories(test_fill_proto PRIVATE src)
add_test(NAME fill_proto COMMAND test_fill_proto)
set_tests_properties(fill_proto PROPERTIES ENVIRONMENT "VELAD_BIN=$<TARGET_FILE:velad>")
add_test(NAME cli COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.sh
         $<TARGET_FILE:velad> $<TARGET_FILE:vela>)
add_executable(test_budget tests/test_budget.cpp)
target_include_directories(test_budget PRIVATE src)
add_test(NAME budget COMMAND test_budget)
set_tests_properties(budget PROPERTIES ENVIRONMENT "VELAD_BIN=$<TARGET_FILE:velad>")
add_test(NAME uring_shard COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_uring_shard.sh
         $<TARGET_FILE:velad> $<TARGET_FILE:vela>)
add_test(NAME pack COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pack.sh
         $<TARGET_FILE:vela>)
add_executable(test_hint_latency tests/test_hint_latency.cpp)
target_include_directories(test_hint_latency PRIVATE src)
add_test(NAME hint_latency COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hint_latency.sh
         $<TARGET_FILE:velad> $<TARGET_FILE:test_hint_latency> ${CMAKE_CURRENT_SOURCE_DIR})

if(VELA_CUDA)
  set(CMAKE_CUDA_COMPILER /usr/bin/nvcc)
  enable_language(CUDA)
  set(CMAKE_CUDA_ARCHITECTURES 86)
  add_executable(velad_cuda src/velad/main.cpp src/vela/cuda_pool.cu src/vela/page_sum.cu src/vela/uring.cpp)
  target_include_directories(velad_cuda PRIVATE src)
  target_link_libraries(velad_cuda PRIVATE pthread)
  add_test(NAME cuda_start COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_start.sh
           $<TARGET_FILE:velad_cuda> $<TARGET_FILE:vela>)
  add_executable(test_h2d tests/test_h2d.cpp)
  target_include_directories(test_h2d PRIVATE src)
  add_test(NAME h2d COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h2d.sh
           $<TARGET_FILE:velad_cuda> $<TARGET_FILE:test_h2d>)
  add_executable(test_prefetch tests/test_prefetch.cpp)
  target_include_directories(test_prefetch PRIVATE src)
  add_test(NAME prefetch COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prefetch.sh
           $<TARGET_FILE:velad_cuda> $<TARGET_FILE:test_prefetch>)
  add_executable(test_page_sum tests/test_page_sum.cu src/vela/page_sum.cu)
  target_include_directories(test_page_sum PRIVATE src)
  add_test(NAME page_sum COMMAND test_page_sum)
  add_executable(test_fill_addr tests/test_fill_addr.cpp)
  target_include_directories(test_fill_addr PRIVATE src)
  add_test(NAME fill_addr COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fill_addr.sh
           $<TARGET_FILE:velad_cuda> $<TARGET_FILE:test_fill_addr>)
  set_tests_properties(cuda_start h2d prefetch fill_addr PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_dequant_gpu tests/test_dequant_gpu.cpp src/rt/dequant.cu)
  target_include_directories(test_dequant_gpu PRIVATE src)
  target_compile_options(test_dequant_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_dequant_gpu COMMAND test_dequant_gpu)

  add_executable(test_ptq1_gpu tests/test_ptq1_gpu.cpp src/rt/ptq1.cu)
  target_include_directories(test_ptq1_gpu PRIVATE src)
  target_compile_options(test_ptq1_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_ptq1_gpu COMMAND test_ptq1_gpu)

  add_executable(test_page_dequant tests/test_page_dequant.cpp src/rt/ptq1.cu)
  target_include_directories(test_page_dequant PRIVATE src)
  target_compile_options(test_page_dequant PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_page_dequant COMMAND test_page_dequant)

  add_executable(test_matvec_gpu tests/test_matvec_gpu.cpp src/rt/matvec_ptq1.cu)
  target_include_directories(test_matvec_gpu PRIVATE src)
  target_compile_options(test_matvec_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_matvec_gpu COMMAND test_matvec_gpu)

  add_executable(test_matvec_chunk_gpu tests/test_matvec_chunk_gpu.cpp src/rt/matvec_ptq1.cu)
  target_include_directories(test_matvec_chunk_gpu PRIVATE src)
  target_compile_options(test_matvec_chunk_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_matvec_chunk_gpu COMMAND test_matvec_chunk_gpu)

  add_executable(test_ssm_gpu tests/test_ssm_gpu.cpp src/rt/ssm_cuda.cu)
  target_include_directories(test_ssm_gpu PRIVATE src)
  target_compile_options(test_ssm_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_ssm_gpu COMMAND test_ssm_gpu)

  add_executable(test_attn_gpu tests/test_attn_gpu.cpp src/rt/attn_cuda.cu)
  target_include_directories(test_attn_gpu PRIVATE src)
  target_compile_options(test_attn_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_attn_gpu COMMAND test_attn_gpu)

  add_executable(test_ffn_gpu tests/test_ffn_gpu.cpp src/rt/ffn_cuda.cu src/rt/fwht.cu)
  target_include_directories(test_ffn_gpu PRIVATE src)
  target_compile_options(test_ffn_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_ffn_gpu COMMAND test_ffn_gpu)

  add_executable(test_hadamard_gpu tests/test_hadamard_gpu.cpp src/rt/fwht.cu)
  target_include_directories(test_hadamard_gpu PRIVATE src)
  target_compile_options(test_hadamard_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  add_test(NAME rt_hadamard_gpu COMMAND test_hadamard_gpu)

  # Срез 3: вытеснение 4-МиБ run в pinned host-зеркало и возврат байт-в-байт.
  add_executable(test_gpu_arena tests/test_gpu_arena.cu)
  target_include_directories(test_gpu_arena PRIVATE src)
  add_test(NAME rt_gpu_arena COMMAND test_gpu_arena)

  # M4c: резидентная GPU-сессия – веса в VRAM один раз, состояние между токенами.
  add_executable(velart_gpu src/rt/gpu_main.cpp src/rt/gpu_session.cpp src/vela/uring.cpp
                 src/rt/matvec_ptq1.cu src/rt/ssm_cuda.cu src/rt/attn_cuda.cu
                 src/rt/ffn_cuda.cu src/rt/fwht.cu)
  target_link_libraries(velart_gpu PRIVATE vela_rt cuda)
  target_include_directories(velart_gpu PRIVATE src)
  target_compile_options(velart_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
endif()

# Рантайм весов (docs/runtime.md). Хостовая часть собирается всегда, CUDA-ядра следующим срезом.
add_library(vela_rt STATIC src/rt/safetensors.cpp src/rt/gguf.cpp src/rt/hadamard.cpp src/rt/layer.cpp)
target_include_directories(vela_rt PUBLIC src)
target_compile_options(vela_rt PRIVATE -Wall -Wextra -Werror)

add_executable(velart src/rt/main.cpp)
target_link_libraries(velart PRIVATE vela_rt)
target_compile_options(velart PRIVATE -Wall -Wextra -Werror)

add_executable(test_json tests/test_json.cpp)
target_include_directories(test_json PRIVATE src)
target_compile_options(test_json PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_json COMMAND test_json)

add_executable(test_safetensors tests/test_safetensors.cpp)
target_link_libraries(test_safetensors PRIVATE vela_rt)
target_compile_options(test_safetensors PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_st COMMAND test_safetensors)

add_executable(test_dequant tests/test_dequant.cpp)
target_include_directories(test_dequant PRIVATE src)
target_compile_options(test_dequant PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_dequant COMMAND test_dequant)

add_executable(test_dequant_q4k tests/test_dequant_q4k.cpp)
target_include_directories(test_dequant_q4k PRIVATE src)
target_compile_options(test_dequant_q4k PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_dequant_q4k COMMAND test_dequant_q4k)

add_test(NAME rt_cli COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rt_cli.sh $<TARGET_FILE:velart>)

add_executable(test_gguf_rt tests/test_gguf_rt.cpp)
target_link_libraries(test_gguf_rt PRIVATE vela_rt)
target_compile_options(test_gguf_rt PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_gguf COMMAND test_gguf_rt)

add_executable(test_ptq1 tests/test_ptq1.cpp)
target_include_directories(test_ptq1 PRIVATE src)
target_compile_options(test_ptq1 PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_ptq1 COMMAND test_ptq1)

add_executable(test_gdn tests/test_gdn.cpp)
target_link_libraries(test_gdn PRIVATE vela_rt)
target_compile_options(test_gdn PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_gdn COMMAND test_gdn)

add_executable(test_kv_arena tests/test_kv_arena.cpp)
target_link_libraries(test_kv_arena PRIVATE vela_rt)
add_test(NAME kv_arena COMMAND test_kv_arena)

add_executable(test_arena_budget tests/test_arena_budget.cpp)
target_link_libraries(test_arena_budget PRIVATE vela_rt)
target_compile_options(test_arena_budget PRIVATE -Wall -Wextra -Werror)
add_test(NAME arena_budget COMMAND test_arena_budget)

add_executable(test_hadamard tests/test_hadamard.cpp)
target_link_libraries(test_hadamard PRIVATE vela_rt)
target_compile_options(test_hadamard PRIVATE -Wall -Wextra -Werror)
add_test(NAME rt_hadamard COMMAND test_hadamard)
add_test(NAME rt_bonsai_cli COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bonsai_cli.sh $<TARGET_FILE:velart>)

# M1: состояние SSM-слоёв в страницах арены. Тест идёт на реальной модели, если она есть.
set(VELA_BONSAI_GGUF "$ENV{BONSAI_GGUF}" CACHE FILEPATH "Bonsai GGUF for layer arena parity")
if(NOT VELA_BONSAI_GGUF AND EXISTS "/home/bezoom/storage/vela/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
  set(VELA_BONSAI_GGUF "/home/bezoom/storage/vela/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
endif()
if(VELA_BONSAI_GGUF)
  add_test(NAME layer_arena COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_layer_arena.sh
           $<TARGET_FILE:velart> ${VELA_BONSAI_GGUF})
endif()
if(VELA_BONSAI_GGUF)
  add_test(NAME generate COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_generate.sh
           $<TARGET_FILE:velart> ${VELA_BONSAI_GGUF})
endif()

if(VELA_CUDA)
  add_executable(test_layer0_gpu tests/test_layer0_gpu.cpp
                 src/rt/matvec_ptq1.cu src/rt/ssm_cuda.cu src/rt/attn_cuda.cu
                 src/rt/ffn_cuda.cu src/rt/fwht.cu)
  target_link_libraries(test_layer0_gpu PRIVATE vela_rt)
  target_include_directories(test_layer0_gpu PRIVATE src)
  target_compile_options(test_layer0_gpu PRIVATE
                         $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  if(VELA_BONSAI_GGUF)
    add_test(NAME rt_layer0_gpu COMMAND test_layer0_gpu $<TARGET_FILE:velart> ${VELA_BONSAI_GGUF})
  endif()

  add_executable(test_stack_gpu tests/test_stack_gpu.cpp
                 src/rt/matvec_ptq1.cu src/rt/ssm_cuda.cu src/rt/attn_cuda.cu
                 src/rt/ffn_cuda.cu src/rt/fwht.cu)
  target_link_libraries(test_stack_gpu PRIVATE vela_rt)
  target_include_directories(test_stack_gpu PRIVATE src)
  target_compile_options(test_stack_gpu PRIVATE
                         $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
  if(VELA_BONSAI_GGUF)
    add_test(NAME rt_stack_gpu COMMAND test_stack_gpu $<TARGET_FILE:velart> ${VELA_BONSAI_GGUF} 63)
    add_test(NAME rt_decode_gpu
             COMMAND test_stack_gpu $<TARGET_FILE:velart> ${VELA_BONSAI_GGUF} 15 1 2 3 4)
    add_test(NAME rt_session_gpu COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gpu_session.sh
             $<TARGET_FILE:velart_gpu> $<TARGET_FILE:velart> ${VELA_BONSAI_GGUF})
    add_test(NAME prefix_cache
             COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prefix_cache.sh
             $<TARGET_FILE:velart_gpu> ${VELA_BONSAI_GGUF})
    add_test(NAME conv_replay
             COMMAND $<TARGET_FILE:velart_gpu> replay ${VELA_BONSAI_GGUF}
             --tokens 1,2,3,4 --steps 1,3,7 --ctx 32)
    add_test(NAME spec_decode
             COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spec.sh
             $<TARGET_FILE:velart_gpu> ${VELA_BONSAI_GGUF})
  endif()
endif()
