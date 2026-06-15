cmake_minimum_required(VERSION 3.10)

project(renderer)

set(SOURCES
  src/main.c
)

add_executable(renderer ${SOURCES})
target_include_directories(renderer PRIVATE inc)
target_compile_definitions(renderer PRIVATE _GNU_SOURCE _FORTIFY_SOURCE=3)
target_compile_options(renderer PRIVATE -O3 -fsanitize=address)
target_link_options(renderer PRIVATE -fsanitize=address)
target_link_libraries(renderer PRIVATE vulkan)
# Every build: run command
add_custom_command(TARGET renderer POST_BUILD
  COMMAND glslangValidator -V ${CMAKE_CURRENT_SOURCE_DIR}/shader.comp -o ${CMAKE_CURRENT_SOURCE_DIR}/shader.spv
)