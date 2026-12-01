cmake_minimum_required(VERSION 3.16)
project(iraspa-webgpu-docs LANGUAGES NONE)

find_program(DOXYGEN_PATH doxygen REQUIRED)

if(NOT DOXYGEN_PATH)
  message(FATAL_ERROR "Doxygen is needed to build the documentation. Please install it on your system")
else()
  message(STATUS "Doxygen found: ${DOXYGEN_PATH}")

  file(DOWNLOAD https://raw.githubusercontent.com/jothepro/doxygen-awesome-css/v2.3.1/doxygen-awesome.css
       ${CMAKE_CURRENT_LIST_DIR}/doxygen-awesome.css)
  file(DOWNLOAD https://raw.githubusercontent.com/jothepro/doxygen-awesome-css/v2.3.1/doxygen-awesome-sidebar-only.css
       ${CMAKE_CURRENT_LIST_DIR}/doxygen-awesome-sidebar-only.css)

  get_filename_component(IRASPA_WEBGPU_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

  add_custom_target(documentation
    COMMAND ${DOXYGEN_PATH} ${CMAKE_CURRENT_LIST_DIR}/Doxyfile
    WORKING_DIRECTORY ${IRASPA_WEBGPU_ROOT}
    BYPRODUCTS ${IRASPA_WEBGPU_ROOT}/build/html/index.html
    COMMENT "Generating iRASPA-WebGPU documentation with Doxygen"
  )
  add_custom_command(
    TARGET documentation POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo
            "Documentation successfully generated. Preview: ${IRASPA_WEBGPU_ROOT}/build/html/index.html")
endif()
