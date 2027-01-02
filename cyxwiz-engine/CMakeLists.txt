cmake_minimum_required(VERSION 3.20)

project(cyxwiz-engine)

include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CyxWizHtmlParser.cmake")

option(CYXWIZ_ENABLE_TRACY "Enable optional Tracy profiler integration when Tracy is installed" OFF)
include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CyxWizDataConvert.cmake")

# Find packages
find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(Stb REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
if(CYXWIZ_HAS_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
endif()
find_package(httplib CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)

if(CYXWIZ_ENABLE_TRACY)
    find_package(Tracy CONFIG QUIET)
    if(Tracy_FOUND)
        message(STATUS "Tracy found - CyxWiz semantic profiling zones enabled")
    else()
        message(WARNING "CYXWIZ_ENABLE_TRACY=ON but Tracy was not found - profiling zones compile as no-ops")
    endif()
endif()

# Cross-platform native file dialogs
find_package(nfd CONFIG REQUIRED)

# Plugin training hooks and the training core (TOFIX118 P2): shared with the
# Server Node. This also owns Arrow/Parquet discovery and portable target
# normalization for the training core and the Engine's Data Studio.
include(${CMAKE_SOURCE_DIR}/cmake/CyxWizTrainingCore.cmake)
message(STATUS "Apache Arrow ${Arrow_VERSION} found - Columnar data support enabled")

# DuckDB for zero-copy SQL queries on Arrow tables
find_package(DuckDB CONFIG REQUIRED)
message(STATUS "DuckDB found - SQL query engine enabled")
if(NOT TARGET duckdb AND TARGET duckdb_static)
    add_library(duckdb ALIAS duckdb_static)
endif()

# Optional: HDF5 support for data files
find_package(HighFive CONFIG)
if(HighFive_FOUND)
    message(STATUS "HighFive found - HDF5 support enabled")
    set(CYXWIZ_HAS_HDF5 ON)
else()
    message(WARNING "HighFive not found - HDF5 support disabled")
    set(CYXWIZ_HAS_HDF5 OFF)
endif()


# OpenCV for image processing and augmentation (REQUIRED)
find_package(OpenCV CONFIG REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION} found - Image processing enabled")
set(CYXWIZ_HAS_OPENCV ON)

# ImNodes for visual node editor - integrated manually
# Source: https://github.com/Nelarius/imnodes

# ImPlot3D 0.2 for 3D plots (TOFIX134 P4; vendored, see external/implot3d/SOURCE.md),
# compiled as upstream ships it, without our warning level. Every target that
# compiles the plot view links it.
add_library(cyxwiz-implot3d STATIC
    external/implot3d/implot3d.cpp
    external/implot3d/implot3d_items.cpp
    external/implot3d/implot3d_meshes.cpp
)
target_include_directories(cyxwiz-implot3d PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/external/implot3d)
target_link_libraries(cyxwiz-implot3d PUBLIC imgui::imgui)
if(MSVC)
    target_compile_options(cyxwiz-implot3d PRIVATE /W0)
else()
    target_compile_options(cyxwiz-implot3d PRIVATE -w)
endif()

# Plugin SDK: headers only (TOFIX125 P5 step 5.2). PluginContext is an
# interface the Engine implements and the fingerprint is computed inline, so a
# plugin links no CyxWiz library, and the headers need only the standard
# library and the backend: a plugin that logs, draws or reads JSON links
# spdlog, ImGui or nlohmann_json itself.
#
# The public headers are copied into one folder (paths relative to src/,
# included as "plugin/plugin_types.h"); plugins see that folder and not the
# Engine's src/, so a plugin that reaches into the Engine fails to build.
set(CYXWIZ_PLUGIN_SDK_HEADERS
    plugin/plugin_types.h
    plugin/plugin_context.h
    plugin/plugin_fingerprint.h
    plugin/plugin_ui.h
    plugin/environment_api.h
    plugin/environment_state_api.h
    plugin/environment_world_api.h
    plugin/interfaces/i_environment_batch_world.h
    plugin/environment_plugin.h
    plugin/environment_text.h
    plugin/interfaces/arrow_c_stream.h
    plugin/interfaces/i_analytics_provider.h
    plugin/interfaces/i_command_provider.h
    plugin/interfaces/i_assistant_provider.h
    plugin/interfaces/i_data_provider.h
    plugin/interfaces/i_node_provider.h
    plugin/interfaces/i_simulation_provider.h
    plugin/interfaces/i_environment_provider.h
    plugin/interfaces/i_environment_batch_state.h
    plugin/interfaces/i_environment_evaluation_provider.h
    plugin/interfaces/i_environment_rules_provider.h
    plugin/interfaces/i_task_provider.h
    plugin/interfaces/i_panel_provider.h
    plugin/interfaces/i_preferences_provider.h
    plugin/interfaces/i_program_service.h
    plugin/interfaces/i_tensor_node_provider.h
    plugin/interfaces/i_training_hook.h
    core/extension_node_contract.h
    core/node_metadata.h
    core/graph_model.h
)
set(CYXWIZ_PLUGIN_SDK_INCLUDE_DIR "${CMAKE_BINARY_DIR}/sdk/include")
foreach(_sdk_header ${CYXWIZ_PLUGIN_SDK_HEADERS})
    configure_file(src/${_sdk_header} "${CYXWIZ_PLUGIN_SDK_INCLUDE_DIR}/${_sdk_header}" COPYONLY)
endforeach()
add_library(cyxwiz-plugin-sdk INTERFACE)
target_include_directories(cyxwiz-plugin-sdk INTERFACE "${CYXWIZ_PLUGIN_SDK_INCLUDE_DIR}")
# plugin_fingerprint.h reads the SDK version (cyxwiz/version.h) and, when a
# plugin includes the backend, the ArrayFire version.
target_include_directories(cyxwiz-plugin-sdk INTERFACE $<TARGET_PROPERTY:cyxwiz-backend,INTERFACE_INCLUDE_DIRECTORIES>)
target_compile_features(cyxwiz-plugin-sdk INTERFACE cxx_std_20)
# CyxWiz::PluginSDK, the plugin helpers and the SDK install rules.
include(${CMAKE_SOURCE_DIR}/cmake/CyxWizPluginSDK.cmake)

# The Engine's side of the plugin system: registries, permissions,
# signatures, crash isolation and the fingerprint check. Linked by the Engine
# and its tests, never by a plugin.
add_library(cyxwiz-plugin-host STATIC
    src/plugin/registries/plugin_panel_registry.cpp
    src/plugin/registries/plugin_command_registry.cpp
    src/plugin/registries/plugin_preferences_registry.cpp
    src/plugin/registries/plugin_simulation_registry.cpp
    src/plugin/environment_client.cpp
    src/plugin/registries/plugin_environment_registry.cpp
    src/plugin/registries/plugin_task_registry.cpp
    src/plugin/builtin/classic_control_environments.cpp
    src/plugin/registries/plugin_data_loader_registry.cpp
    src/plugin/registries/plugin_analytics_registry.cpp
    src/plugin/security/permission_store.cpp
    src/plugin/security/permission_requests.cpp
    src/plugin/security/file_hash.cpp
    src/plugin/security/safe_execute.cpp
    src/plugin/security/tweetnacl.c
    src/plugin/plugin_fingerprint.cpp
    src/plugin/plugin_programs.cpp
    src/core/child_process.cpp
    src/core/rl/task_check.cpp  # holds an environment against its contract
)
# The Engine reads the same headers from src/ (never also from the SDK copy).
target_include_directories(cyxwiz-plugin-host PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    $<TARGET_PROPERTY:cyxwiz-backend,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(cyxwiz-plugin-host PUBLIC
    cyxwiz-training-hooks
    Arrow::arrow_shared
    spdlog::spdlog
    nlohmann_json::nlohmann_json
    imgui::imgui
)
# The Engine's build fingerprint names its ImGui (plugin_fingerprint.h), so a
# plugin with panels built with another ImGui is refused. Every target that
# loads plugins links this library.
target_compile_definitions(cyxwiz-plugin-host PUBLIC CYXWIZ_PLUGIN_IMGUI=1)
set_target_properties(cyxwiz-plugin-host PROPERTIES
    CXX_STANDARD 20
    POSITION_INDEPENDENT_CODE ON
)

# Source files
set(ENGINE_SOURCES
    src/application.cpp
    src/gui/plot/plot_capture_gl.cpp
    src/auth/auth_client.cpp
    src/core/project_manager.cpp
    src/core/engine_config.cpp
    src/core/user_folders.cpp
    src/core/python_detector.cpp
    src/core/python_package_smoke.cpp
    src/core/window_manager.cpp
    src/core/installer_catalog_arguments.cpp
    src/core/engine_instance.cpp
    src/core/settings_folder_move.cpp
    src/core/route_qualification_service.cpp
    src/core/route_recommendation.cpp
    src/core/compute_device_presentation.cpp
    src/core/python_repl_presentation.cpp
    src/core/runtime_log_presentation.cpp
    src/core/console_commands_presentation.cpp
    src/core/sql_step_presentation.cpp
    src/core/named_inputs_presentation.cpp
    src/core/sql_plan.cpp
    src/core/sql_editing.cpp
    src/core/guided_sql.cpp
    src/core/appearance_options.cpp
    src/core/data_registry_core.cpp
    src/core/data_registry_publication.cpp
    src/core/data_registry_sparse.cpp
    src/core/data_registry.cpp
    src/core/loaded_data_report.cpp
    src/core/data_registry_config.cpp
    src/core/data_registry_utils.cpp
    src/core/dataset_catalog.cpp
    src/core/dataset_catalog_registry.cpp
    src/core/dataset_picker_presentation.cpp
    src/core/data_studio_presentation.cpp
    src/core/data_studio_checks.cpp
    src/core/data_studio_publish.cpp
    src/core/data_studio_results.cpp
    src/core/ml_readiness.cpp
    src/core/data_convert_service.cpp
    src/core/data_preview_service.cpp
    src/core/datasets/image_csv_dataset.cpp
    src/core/datasets/streaming_dataset.cpp
    src/core/datasets/mnist_dataset.cpp
    src/core/datasets/cifar10_dataset.cpp
    src/core/datasets/csv_dataset.cpp
    src/core/datasets/tsv_dataset.cpp
    src/core/datasets/json_dataset.cpp
    src/core/datasets/txt_dataset.cpp
    src/core/datasets/image_folder_dataset.cpp
    src/core/datasets/custom_dataset.cpp
    src/core/sparse_feature_dataset_cache.cpp
    src/core/image_batchers.cpp
    src/core/image_dataset_batcher.cpp
    src/core/image_quality_analysis.cpp
    src/core/prepared_image_rows.cpp
    src/core/prepared_image_set.cpp
    src/core/image_index.cpp
    src/core/image_split_counts.cpp
    src/core/media_row_filter_index.cpp  # which files a Row Filter leaves out, by the set's index
    src/core/image_split_presentation.cpp
    src/core/image_index_service.cpp
    src/core/image_profile_presentation.cpp
    src/core/image_gallery_presentation.cpp
    src/core/sample_gallery_presentation.cpp
    src/core/sample_parts.cpp
    src/core/graph_sounds.cpp
    src/core/recipe_presentation.cpp
    src/core/leave_out.cpp
    src/core/image_recipe_presentation.cpp
    src/core/sound_recipe_presentation.cpp
    src/core/image_pixels.cpp
    src/core/image_viewer.cpp
    src/core/image_pipeline_preview.cpp
    src/core/image_channel_stats.cpp
    src/core/quality_analyzer_presentation.cpp
    src/core/word_embeddings_presentation.cpp
    src/core/audio_clip_list.cpp
    src/core/audio_dataset_batcher.cpp
    src/core/audio_manifest.cpp
    src/core/prepared_audio_reader.cpp
    src/core/prepared_audio_set.cpp
    src/core/data_types.cpp
    src/core/data_parts.cpp
    src/core/part_reader.cpp
    src/core/counted_list_reader.cpp
    src/core/picture_reader.cpp
    src/core/sound_reader.cpp
    src/core/column_check.cpp
    src/core/data_columns_presentation.cpp
    src/core/table_head.cpp
    src/core/data_loader_presentation.cpp
    src/core/data_loader_facts.cpp
    src/core/batch_view_presentation.cpp
    src/core/batch_preview_source.cpp
    src/core/pitch_statistics_fit.cpp
    src/core/project_cache_dir.cpp
    src/core/waveform_batch.cpp
    src/core/worker_pool.cpp
    src/core/text_arrow_adapter.cpp
    src/core/duckdb_connector.cpp
    src/core/session_query_engine.cpp
    src/core/session_query_service.cpp
    src/core/query_result_cache.cpp
    src/core/asset_preview.cpp
    src/core/asset_preview_task.cpp
    src/core/audio_player.cpp  # the one place miniaudio is compiled
    src/core/clip_preview.cpp
    src/core/heard_clip.cpp
    src/core/sound_recipe_preview.cpp
    src/core/sound_index.cpp
    src/core/sound_index_service.cpp
    src/core/sound_gallery_presentation.cpp
    src/core/sound_profile_presentation.cpp
    src/core/sound_feature_stats.cpp
    src/core/sound_presentation.cpp
    src/core/model_window_presentation.cpp
    src/core/model_window_session.cpp
    src/core/speak_presentation.cpp
    src/core/speak_session.cpp
    src/core/sound_spectrum.cpp
    src/core/clean_presentation.cpp
    src/core/clean_session.cpp
    src/core/compare_presentation.cpp
    src/core/compare_session.cpp
    src/core/voice_model.cpp
    src/core/asset_tree.cpp
    src/core/dataset_table_slice.cpp
    src/core/table_grid_rows.cpp
    src/core/dataset_contract.cpp
    src/core/column_role_store.cpp
    src/core/dataset_profiler.cpp
    src/core/data_explore.cpp
    src/core/explore_presentation.cpp
    src/core/transform_step_presentation.cpp
    src/core/stats_explore.cpp src/core/explore_read.cpp
    src/core/time_to_event_explore.cpp
    src/core/stats_presentation.cpp
    src/core/groups_explore.cpp
    src/core/groups_presentation.cpp
    src/core/explore_plugins_presentation.cpp
    src/core/dataset_column_stream.cpp
    src/core/series_explore.cpp
    src/core/time_steps.cpp
    src/core/series_presentation.cpp
    src/core/signal_explore.cpp
    src/core/signal_presentation.cpp
    src/core/text_explore.cpp
    src/core/linear_algebra_presentation.cpp
    src/core/optimization_presentation.cpp
    src/core/utilities_presentation.cpp
    src/core/system_metrics.cpp
    src/core/monitor_sampler.cpp
    src/core/monitor_presentation.cpp
    src/core/text_presentation.cpp
    src/core/word_map.cpp
    src/core/project_column_roles.cpp
    src/core/dashboard/dashboard_model.cpp
    src/core/dashboard/stop_words.cpp
    src/core/dashboard/sparse_summary.cpp
    src/core/dashboard/dashboard_runtime.cpp
    src/core/dashboard/text_words.cpp
    src/core/dashboard/dashboard_session.cpp
    src/core/dashboard/dashboard_samples.cpp
    src/core/dashboard/sample_waves.cpp
    src/core/pipeline_executor.cpp  # Unified Canvas Phase 2: Moved from data_studio
    src/core/combine_predictions.cpp  # Combine Predictions SQL builder (TOFIX274 274.4a)
    src/core/filter_condition.cpp  # Row Filter condition language (TOFIX129 B-5)
    src/core/filter_condition_sql.cpp
    src/core/dataset_lineage.cpp
    src/core/sql_transform.cpp  # TOFIX101 package C SQL step
    src/core/pipeline_execution_task.cpp  # Task-backed Data Studio execution
    src/core/node_palette.cpp  # TOFIX157 palette curation
    src/core/nodes_panel_presentation.cpp  # TOFIX129 the Nodes panel's model
    src/core/prepared_data_cache.cpp
    src/core/training_input_preparation.cpp
    src/core/fitted_model_step.cpp  # the answer a cross-validation of fitted model steps scores (TOFIX274 274.2c)
    src/core/prepared_step_run.cpp
    src/core/table_package.cpp  # a table graph as a folder that scores new rows without the Engine
    src/core/table_match.cpp  # whether two tables hold the same rows
    src/core/materialization_cache.cpp  # Persistent prepared dataset materialization cache
    src/core/storage_caches.cpp  # Preferences > Storage: measure and clear the prepared-data caches
    src/core/annotation_manager.cpp
    src/core/texture_manager.cpp
    src/core/app_activity.cpp  # macOS: no App Nap while a run, a task or the model server is active
    src/core/async_task_manager.cpp
    src/core/backend_pack_catalog_adapter.cpp
    src/core/backend_pack_manager_model.cpp
    src/core/addon_pack_presentation.cpp  # add-on cards (Installer + Backend Manager)
    src/core/addon_pack_files.cpp  # the add-on cards' check of the installed files (Damaged)
    src/core/runtime_console_commands.cpp
    src/core/runtime_truth_query.cpp
    src/core/runtime_log_filter.cpp
    src/core/runtime_log_inspector.cpp
    src/core/runtime_log_export.cpp
    src/core/support_redaction.cpp
    src/core/large_text_file.cpp
    src/core/dataset_audit.cpp
    src/core/graph_executor.cpp
    src/core/graph_simulation_session.cpp
    src/core/simulation_commands.cpp
    src/core/rl/policy_playback.cpp
    src/core/rl/policy_stress_test.cpp
    src/core/rl/training_watch.cpp
    src/core/rl_device_presentation.cpp
    src/core/task_list_presentation.cpp
    src/core/tutorial_content.cpp
    src/core/rl_dashboard_presentation.cpp
    src/core/project_session.cpp
    src/core/python_package_list.cpp
    src/core/display_text.cpp
    src/gui/panels/policy_playback_panel.cpp
    src/core/image_utils.cpp
    src/core/synthetic_batch.cpp
    src/core/debug_executor.cpp
    src/core/debug_model_session.cpp
    src/core/occlusion.cpp
    src/core/saliency.cpp
    src/core/top_images.cpp
    src/core/dense_contributions.cpp
    src/core/layer_embedding.cpp
    src/core/unit_weights.cpp
    src/core/training_snapshots_presentation.cpp
    src/core/studio_compare_presentation.cpp
    src/core/training_difference.cpp
    src/core/sample_trace_presentation.cpp
    src/core/studio_visuals_presentation.cpp
    src/core/studio_result_trace.cpp
    src/core/debug_sample_source.cpp
    src/core/debug_preparation.cpp
    src/core/debug_numerics.cpp
    src/core/debug_batch_inspector.cpp
    src/core/debug_node_inspector.cpp
    src/core/debug_session_manager.cpp
    src/core/debug_export_correlation_tracer.cpp
    src/core/debug_graph_trace_executor.cpp
    src/core/debug_gradient_health_analyzer.cpp
    src/core/debug_loss_metric_explainer.cpp
    src/core/debug_memory_ownership_tracer.cpp
    src/core/debug_operator_trace_adapter.cpp
    src/core/debug_operator_trace_producer.cpp
    src/core/debug_runtime_backend_classifier.cpp
    src/core/debug_slow_path_detector.cpp
    src/core/debug_training_stall_detector.cpp
    src/core/debug_training_graph_diff.cpp
    src/core/debug_error_code_timeline.cpp
    src/core/preflight_validator.cpp
    src/core/smoke_run_executor.cpp
    src/core/debug_recommendation_engine.cpp
    src/core/debug_run_store.cpp
    src/core/studio_debugger_presentation.cpp
    src/core/layer_view_presentation.cpp
    src/core/where_it_looks_presentation.cpp
    src/core/layer_capture_settings.cpp
    src/core/layer_tensor_reader.cpp
    src/core/training_manager.cpp
    src/core/media_training_recipe.cpp
    src/core/trial_runner.cpp
    src/core/active_model_use.cpp
    src/core/cross_validation_runner.cpp
    src/core/cross_validation_folds.cpp
    src/core/cross_validation_presentation.cpp
    src/core/test_executor.cpp
    src/core/test_metrics.cpp
    src/core/one_vs_rest_curves.cpp
    src/core/test_executor_sequence.cpp
    # Node executors (shared logic for nodes and panels)
    src/core/node_executors/pipeline_operator_factory.cpp
    src/core/node_executors/time_series_window_operator.cpp  # Phase 4 Band 1
    src/core/node_executors/time_series_segment_operator.cpp # Gap-safe segments
    src/core/node_executors/row_count_check_operator.cpp
    src/core/node_executors/time_series_split_operator.cpp   # Phase 4 Band 2
    src/core/node_executors/differencing_operator.cpp        # Phase 4 Band 1
    src/core/node_executors/time_series_features_operator.cpp  # Phase 4 Band 1
    src/core/node_executors/text_tokenizer_operator.cpp
    src/core/node_executors/word_embeddings_operator.cpp
    src/core/fasttext_model_store.cpp
    src/core/word_vectors_training_record.cpp
    src/core/node_executors/tree_classification_utils.cpp
    src/core/node_executors/text_token_windows.cpp      # Fix B Band 1
    src/core/node_executors/text_feature_matrix.cpp          # Shared dense/CSR text output
    src/core/node_executors/tfidf_vectorizer_operator.cpp    # Tool-to-Node Band 1
    src/core/node_executors/count_vectorizer_operator.cpp    # Tool-to-Node Band 1
    src/core/node_executors/pca_operator.cpp                 # Tool-to-Node Band 1
    src/core/node_executors/linear_map.cpp
    src/core/node_executors/linear_algebra_operators.cpp
    src/core/node_executors/portfolio_operator.cpp
    src/core/node_executors/sentiment_analyzer_operator.cpp  # Tool-to-Node Band 1
    src/core/node_executors/clustering_operators.cpp         # Tool-to-Node Band 1
    src/core/node_executors/feature_rows.cpp
    src/core/node_executors/projection_operators.cpp
    src/core/node_executors/tree_classification_utils.cpp    # Tool-to-Node Band 1
    src/core/node_executors/tree_model_artifact.cpp          # Tool-to-Node Band 1
    src/core/node_executors/decision_tree_model.cpp          # Tool-to-Node Band 1
    src/core/node_executors/decision_tree_trainer.cpp        # Tool-to-Node Band 1
    src/core/node_executors/decision_tree_operator.cpp       # Tool-to-Node Band 1
    src/core/node_executors/random_forest_model.cpp          # Tool-to-Node Band 1
    src/core/node_executors/random_forest_trainer.cpp        # Tool-to-Node Band 1
    src/core/node_executors/random_forest_operator.cpp       # Tool-to-Node Band 1
    src/core/node_executors/classic_model_common.cpp
    src/core/node_executors/classic_model_artifact.cpp
    src/core/node_executors/classic_model_predictor_operator.cpp
    src/core/node_executors/cox_model_operator.cpp
    src/core/node_executors/naive_bayes_operator.cpp
    src/core/node_executors/knn_operator.cpp
    src/core/node_executors/logistic_regression_operator.cpp
    src/core/node_executors/svm_operators.cpp
    src/core/node_executors/gradient_boosting_model.cpp      # Tool-to-Node Band 1
    src/core/node_executors/gradient_boosting_trainer.cpp    # Tool-to-Node Band 1
    src/core/node_executors/gradient_boosting_operator.cpp   # Tool-to-Node Band 1
    src/core/node_executors/gradient_tree_learner.cpp        # TOFIX274 gradient trees on (g, h)
    src/core/node_executors/tree_model_predictor_operator.cpp # Tool-to-Node Band 1
    src/core/node_executors/part_scores.cpp                  # TOFIX274 score of each part, outcome line
    src/core/node_executors/time_to_event_step.cpp           # TOFIX274 what the Cox Model and boosting on times share
    src/core/node_executors/signal_processing_operators.cpp  # Tool-to-Node Band 1
    src/core/node_executors/regression_operators.cpp         # Tool-to-Node Band 1
    src/core/node_executors/hypothesis_test_operator.cpp
    src/core/node_executors/training_evaluation_operator.cpp
    src/core/node_executors/regression_model_artifact.cpp
    src/core/node_executors/regression_model_predictor_operator.cpp
    src/core/node_executors/preprocessing_operators.cpp      # Tool-to-Node Band 1
    src/core/node_executors/time_series_analysis_operators.cpp  # Phase 5 Band 1
    # Plugin system (loader/manager only; host sources in cyxwiz-plugin-host)
    src/plugin/plugin_loader.cpp
    src/plugin/environment_only_plugin.cpp
    src/plugin/plugin_manager.cpp
    src/plugin/plugin_pack_trust.cpp
    src/plugin/engine_plugin_context.cpp
    src/plugin/plugin_data_formats.cpp
    # Preprocessing system
    # OpenCV Transforms (Phase 1)
    src/preprocessing/morphology_transform.cpp
    # (blur, perspective, pyramid and image_enhancer: in cyxwiz-image-cv)
    # Image utilities
    src/utils/dataset_analyzer.cpp
    src/utils/image_deduplicator.cpp
    src/utils/hdf5_browser.cpp
    src/utils/hdf5_browser_page.cpp
    # Dataset utilities (Phase 2)
    src/utils/segmentation_utils.cpp
    src/utils/shape_utils.cpp
    src/utils/labeling_utils.cpp
    src/core/test_manager.cpp
    src/core/test_predictions_table.cpp
    src/core/test_predictions_metrics.cpp
    src/core/graph_compile_task.cpp
    src/core/model_exporter.cpp
    src/core/language_model_training.cpp
    src/core/model_converter.cpp
    src/core/file_dialogs.cpp
    src/core/formats/text_dataset.cpp
    src/core/formats/timeseries_dataset.cpp
    src/gui/graph_training_launcher.cpp
    src/gui/engine_graph_training_dispatch.cpp
    src/gui/main_window.cpp
    src/gui/main_window_shortcuts.cpp
    src/gui/main_window_compile_report.cpp
    src/gui/main_window_missing_values.cpp  # missing-values fix in the report (TOFIX223 0.3)
    src/gui/missing_values_view.cpp
    src/gui/node_editor.cpp
    src/gui/node_editor_plot.cpp
    src/gui/node_editor_toolbar.cpp
    src/gui/starter_graphs.cpp
    src/gui/simulation_scope_plot.cpp
    src/gui/plot/plot_node_lane.cpp
    src/core/pipeline_type_names.cpp
    src/gui/node_editor_clipboard.cpp
    src/gui/node_editor_codegen.cpp
    src/gui/node_editor_connection.cpp
    src/gui/node_editor_named_inputs.cpp
    src/gui/node_editor_context_menu.cpp
    src/gui/node_editor_freeze.cpp
    src/gui/node_editor_io.cpp
    src/gui/node_editor_subgraph.cpp
    src/gui/node_editor_save_pattern.cpp
    src/gui/subgraph_presentation.cpp
    src/gui/training_flow_canvas.cpp  # the node canvas during a run
    src/gui/studio_canvas_cards.cpp
    src/gui/studio_hover.cpp
    src/gui/studio_navigation.cpp
    src/gui/studio_model.cpp
    src/gui/studio_node_buttons.cpp
    src/gui/node_editor_nodes.cpp
    src/gui/node_editor_validation.cpp
    src/gui/tensor_shape_inference_contract.cpp
    src/gui/node_editor_skip.cpp
    src/gui/node_editor_task_nodes.cpp
    src/gui/rl_task_view.cpp
    src/gui/rl_check_card.cpp
    src/gui/rl_rules_view.cpp
    src/gui/rl_python_view.cpp
    src/gui/rl_setting_field.cpp
    src/gui/rl_evaluate_tab.cpp
    src/gui/node_editor_add_search.cpp
    src/gui/node_editor_icons.cpp
    src/gui/node_documentation.cpp
    src/gui/console.cpp
    src/gui/console_logs.cpp
    src/gui/console_commands.cpp
    src/gui/console_session_model.cpp
    src/gui/console_workbench.cpp
    src/gui/panels/agent_llm_session.cpp
    src/gui/panels/local_shell_process.cpp
    src/gui/panels/local_shell_session.cpp
    src/gui/panels/terminal_buffer.cpp
    src/gui/viewport.cpp
    src/gui/properties.cpp
    src/gui/properties_sequence_fusion.cpp
    src/gui/properties_sql_step.cpp
    src/gui/properties_named_inputs.cpp
    src/gui/properties_subgraph.cpp
    src/gui/sql_workbench.cpp
    src/gui/sql_workbench_plan.cpp
    src/gui/sql_workbench_editing.cpp
    src/gui/sql_editor_pane.cpp
    src/gui/guided_editor.cpp
    src/gui/sql_workbench_guided.cpp
    src/gui/properties_contract.cpp
    src/gui/properties_node_editors.cpp
    src/gui/properties_task_nodes.cpp
    src/gui/properties_plugin_node_editors.cpp
    src/gui/properties_extension_node.cpp
    src/gui/properties_parameter_rules.cpp
    src/gui/properties_rows.cpp
    src/gui/properties_truth.cpp
    src/gui/properties_compiled_card.cpp
    src/gui/properties_kernel_grid.cpp
    src/gui/properties_data_loader.cpp
    src/core/compiled_node_presentation.cpp
    src/core/node_explainer_cyx_decoder.cpp
    src/gui/panels/node_info_explainer.cpp
    src/core/model_summary_presentation.cpp
    src/core/model_explain.cpp
    src/core/model_projector.cpp
    src/core/threshold_calibration.cpp
    src/core/training_health_presentation.cpp
    src/core/compile_report_presentation.cpp
    src/core/missing_values_presentation.cpp  # one-click fix for missing values (TOFIX223 0.3)
    src/core/studio_toolbar_presentation.cpp
    src/core/training_flow_presentation.cpp  # the node canvas during a run
    src/core/data_input_presentation.cpp
    src/core/cloud_datasets_presentation.cpp
    src/core/cloud_source_presentation.cpp
    src/core/credential_store.cpp
    src/core/data_sources_presentation.cpp
    src/core/https_download.cpp  # a dataset's files from Kaggle and Hugging Face
    src/core/hub_datasets.cpp
    src/core/hub_download.cpp
    src/core/hub_origin.cpp
    src/core/hub_sent_files.cpp
    src/core/hub_source_presentation.cpp
    src/core/archive_extract.cpp
    src/core/cloud_connection.cpp
    src/core/test_results_presentation.cpp
    src/core/row_errors_presentation.cpp
    src/core/test_rows_table.cpp
    src/core/tested_rows.cpp
    src/core/pair_scores_chart.cpp
    src/core/test_evaluation_tables.cpp
    src/core/kept_tests.cpp
    src/core/test_results_export.cpp
    src/core/model_export_presentation.cpp
    src/core/model_open_presentation.cpp
    src/core/properties_presentation.cpp
    src/core/layer_inside_presentation.cpp
    src/core/audio_input_presentation.cpp  # the audio Data Input, feature nodes and Normalize in words (TOFIX251 251.7)
    src/core/speaker_presentation.cpp  # the speaker nodes, whole classes apart and Pair Metrics in words (TOFIX251 251.21e)
    src/core/weight_report_presentation.cpp
    src/core/freeze_actions.cpp
    src/core/node_presets.cpp
    src/core/menu_presentation.cpp
    src/core/extension_properties_presentation.cpp
    src/core/plugin_presentation.cpp
    src/core/python_bundle_presentation.cpp
    src/core/python_node_maker.cpp
    src/plugin/plugin_session.cpp
    src/core/start_page_presentation.cpp
    src/core/python_setup_presentation.cpp
    src/core/python_scan_cache.cpp
    src/core/script_text_file.cpp
    src/core/python_tokenizer.cpp
    src/core/text_search.cpp
    src/core/cyx_format.cpp
    src/core/notebook_format.cpp
    src/core/notebook_presentation.cpp
    src/core/markdown_blocks.cpp
    src/core/html_table.cpp
    src/core/language_results.cpp
    src/core/variables_presentation.cpp
    src/core/plot_script.cpp
    src/core/script_keys.cpp
    src/core/editor/text_document.cpp
    src/core/editor/breakpoint_lines.cpp
    src/core/editor/python_highlight.cpp
    src/core/editor/sql_highlight.cpp
    src/core/editor/folding.cpp
    src/core/editor/outline.cpp
    src/core/live_graph_compile.cpp
    src/extension/python/python_node_factory.cpp
    src/extension/python/python_node_provider.cpp
    src/extension/python/python_task_terms.cpp
    src/core/extension_node_presentation.cpp
    src/core/remote_job_presentation.cpp
    src/core/reservation_presentation.cpp
    src/gui/node_config_dialog.cpp
    src/gui/filter_dialog.cpp
    src/gui/quality_analyzer_dialog.cpp
    src/gui/word_embeddings_dialog.cpp
    src/gui/embedding_dialog.cpp
    src/gui/data_input_capabilities.cpp
    src/gui/data_input_preview.cpp
    src/gui/data_preview_table_renderer.cpp
    src/gui/data_input_dialog_preview.cpp
    src/gui/data_input_dialog_profile.cpp
    src/gui/data_input_dialog_helpers.cpp
    src/gui/data_input_dialog_columns.cpp
    src/gui/data_input_columns_page.cpp
    src/gui/data_input_table_check.cpp
    src/gui/data_input_dialog_status_tabs.cpp
    src/gui/data_input_dialog_summary.cpp
    src/gui/data_input_dialog_sequence.cpp
    src/gui/data_input_dialog_source_options.cpp
    src/gui/data_input_dialog_text_cut.cpp
    src/gui/data_input_dialog_cloud_source.cpp
    src/gui/data_input_dialog_hub_source.cpp
    src/gui/hub_source_session.cpp
    src/gui/data_input_dialog_apply.cpp
    src/gui/data_input_dialog_hdf5_restore.cpp
    src/gui/data_input_dialog_hdf5_apply.cpp
    src/gui/data_io_dialogs.cpp
    src/gui/data_loader_generation_tab.cpp
    src/gui/data_loader_dialog.cpp
    src/gui/data_loader_dialog_pins.cpp
    src/gui/data_loader_dialog_batch.cpp
    src/gui/data_loader_dialog_checkpoints.cpp
    src/gui/data_loader_widgets.cpp
    src/gui/generation_settings_widgets.cpp
    src/gui/generation_preview_view.cpp
    src/core/data_convert_task.cpp
    src/core/hdf5_inspection_task.cpp
    src/core/hdf5_source_identity.cpp
    src/core/hdf5_input_settings.cpp
    src/core/hdf5_source_load_task.cpp
    src/core/hdf5_apply_preparation.cpp
    src/core/hdf5_registered_source.cpp
    src/gui/hdf5_loaded_source_verifier.cpp
    src/gui/hdf5_apply_loader.cpp
    src/gui/hdf5_source_inspector.cpp
    src/gui/hdf5_source_inspector_render.cpp
    src/gui/data_input_dialog.cpp
    src/gui/loaders/audio_loader.cpp
    src/gui/loaders/data_loader.cpp
    src/gui/loaders/image_loader.cpp
    src/gui/loaders/tabular_loader.cpp
    src/gui/loaders/text_loader.cpp
    src/gui/panels/toolbar.cpp
    src/gui/panels/toolbar_search.cpp
    src/gui/panels/toolbar_file_dialogs.cpp
    src/gui/panels/toolbar_command_palette.cpp
    src/gui/panels/toolbar_menus.cpp
    src/gui/panels/toolbar_shortcuts_tab.cpp
    src/gui/panels/toolbar_appearance.cpp
    src/gui/panels/toolbar_dialogs.cpp
    src/gui/panels/toolbar_account_dialogs.cpp
    src/gui/panels/toolbar_preferences_dialog.cpp
    src/gui/panels/toolbar_preferences_storage.cpp
    src/gui/panels/toolbar_preferences_studio_debugger.cpp
    src/gui/panels/toolbar_preferences_training.cpp
    src/gui/panels/toolbar_preferences_studio.cpp
    src/gui/panels/toolbar_preferences_tools.cpp
    src/gui/panels/toolbar_preferences_restore.cpp
    src/gui/panels/toolbar_preferences_nodes_panel.cpp
    src/gui/panels/toolbar_preferences_search.cpp
    src/gui/panels/toolbar_preferences_servers.cpp
    src/gui/panels/toolbar_preferences_data_sources.cpp
    src/gui/panels/toolbar_backend_manager.cpp
    src/gui/panels/toolbar_backend_addons.cpp
    src/gui/panels/toolbar_compute_devices.cpp
    src/gui/dataset_picker.cpp
    src/gui/dataset_source.cpp
    src/gui/ui_buttons.cpp
    src/gui/ui_tokens.cpp
    src/gui/ui_widgets.cpp
    src/gui/measure_table.cpp
    src/gui/plugin_permission_request.cpp
    src/gui/plugin_ui_kit.cpp
    src/gui/frame_metrics.cpp
    src/gui/panel_memory.cpp
    src/gui/separate_windows.cpp
    src/gui/python_language.cpp
    src/gui/code_editor.cpp
    src/gui/ui_platform.cpp
    src/gui/dialogs/create_project_dialog.cpp
    src/gui/dialogs/new_file_dialog.cpp
    src/gui/dialogs/about_dialog.cpp
    src/gui/panels/toolbar_search_dialogs.cpp
    src/gui/panels/asset_browser.cpp
    src/gui/file_browser_launch.cpp
    src/gui/python_bundle_ui.cpp
    src/gui/python_node_calls.cpp
    src/gui/panels/create_node_dialog.cpp
    src/gui/panels/training_dashboard.cpp
    src/gui/panels/training_plot_panel.cpp
    src/gui/panels/training_preference.cpp
    src/core/training_dashboard_presentation.cpp
    src/core/preference_presentation.cpp
    src/gui/panels/training_word_vector_runs.cpp
    src/core/word_vector_runs.cpp
    src/core/series_decimation.cpp
    src/gui/plot/plot_style.cpp
    src/core/plot/plot_model.cpp
    src/core/plot/plot_scales.cpp
    src/core/plot/plot_prepare.cpp
    src/core/plot/plot_graph.cpp
    src/core/plot/plot_image.cpp
    src/core/plot/plot_presets.cpp
    src/core/plot/plot_tree_model.cpp
    src/core/plot/python_plot_request.cpp
    src/core/plot/plot_layout.cpp
    src/core/plot/world_map.cpp
    src/core/plot/plot_export.cpp
    src/core/plot/plot_table_source.cpp
    src/gui/plot/plot_view.cpp
    src/gui/plot/plot_view3d.cpp
    src/gui/plot/plot_view_graph.cpp
    src/gui/plot/plot_view_boundary.cpp
    src/gui/plot/plot_window.cpp
    src/gui/plot/plot_window_images.cpp
    src/gui/plot/plot_window_boundary.cpp
    src/core/plot/decision_boundary.cpp
    src/core/plot/decision_boundary_source.cpp
    src/core/plot/neural_boundary_source.cpp
    src/core/plot/boundary_fitted_steps.cpp
    src/gui/plot/plot_images_view.cpp
    src/gui/plot/column_picker.cpp
    src/core/plot/node_result_plan.cpp
    src/core/plot/plot_arrow_source.cpp
    src/gui/panels/plot_output_panel.cpp
    src/gui/panels/python_repl_session.cpp
    src/gui/panels/script_editor.cpp
    src/gui/panels/script_editor_edit.cpp
    src/gui/panels/script_editor_search.cpp
    src/gui/panels/script_editor_find.cpp
    src/gui/panels/script_editor_chrome.cpp
    src/gui/panels/script_editor_disk.cpp
    src/gui/panels/script_editor_notebook.cpp
    src/gui/panels/script_editor_notebook_outputs.cpp
    src/gui/panels/script_editor_notebook_side.cpp
    src/gui/panels/script_editor_language.cpp
    src/gui/panels/script_editor_language_cards.cpp
    src/gui/markdown_view.cpp
    src/gui/panels/script_editor_settings.cpp
    src/gui/panels/script_editor_cells.cpp
    src/gui/panels/script_editor_debug.cpp
    src/gui/panels/script_editor_completion.cpp
    src/gui/panels/script_editor_save.cpp
    src/gui/panels/script_editor_execution.cpp
    src/gui/panels/script_editor_files.cpp
    src/gui/panels/script_editor_file_workflow.cpp
    src/gui/panels/script_editor_large_file.cpp
    src/gui/table_grid.cpp
    src/gui/table_grid_menus.cpp
    src/gui/panels/table_viewer.cpp
    src/gui/panels/table_viewer_dialogs.cpp
    src/gui/panels/table_viewer_editing.cpp
    src/gui/panels/table_viewer_stats.cpp
    src/gui/panels/table_viewer_tabs.cpp
    src/gui/panels/table_viewer_plot.cpp
    src/gui/panels/connection_dialog.cpp
    src/gui/panels/connection_dialog_job_fit.cpp
    src/gui/panels/connection_dialog_reservation.cpp
    src/gui/dialogs/python_setup_dialog.cpp
    src/gui/dialogs/start_page.cpp
    # Phase 5: Dataset Manager removed - functionality moved to node-based workflow
    # Interactive annotation tools (Phase 4) - kept for future Annotation Editor panel
    src/gui/annotation/annotation_tools.cpp
    # Annotation Editor Panel (Phase 2 - UI Consolidation)
    src/gui/panels/annotation_editor_panel.cpp
    src/gui/panels/task_progress_panel.cpp
    src/gui/panels/python_node_maker_panel.cpp
    src/gui/panels/theme_editor.cpp
    src/gui/panels/monitor_panel.cpp
    src/gui/panels/monitor_panel_loaded_data.cpp
    src/gui/panels/monitor_panel_frames.cpp
    src/core/frame_times.cpp
    src/gui/panels/pattern_browser.cpp
    src/gui/panels/variable_explorer.cpp
    src/gui/variables_view.cpp
    src/gui/panels/export_dialog.cpp
    src/gui/panels/import_dialog.cpp
    src/gui/panels/deployment_dialog.cpp
    src/gui/panels/python_settings_panel.cpp
    src/network/deployment_client.cpp
    src/inference/local_inference_server.cpp
    src/inference/bert_encoder_inference_contract.cpp
    src/inference/language_model_inference_contract.cpp
    src/inference/metric_learning_inference_input.cpp
    src/inference/numeric_inference_input.cpp
    src/inference/text_inference_input.cpp
    src/core/language_model_chat.cpp
    src/core/language_model_checkpoints.cpp
    src/core/resume_run_presentation.cpp
    src/core/language_model_loader.cpp
    src/core/human_feedback.cpp
    src/core/reward_model.cpp
    src/core/language_rollout.cpp
    src/core/rollout_records.cpp
    src/core/language_ppo_step.cpp
    src/gui/language_graph_panel.cpp
    src/core/language_cycle.cpp
    src/core/language_ppo.cpp
    src/gui/panels/language_ppo_panel.cpp
    src/core/grpo_step.cpp
    src/core/grpo_trainer.cpp
    src/gui/panels/grpo_panel.cpp
    src/gui/panels/human_feedback_panel.cpp
    src/gui/panels/rollout_panel.cpp
    # DNN inference (Phase 3)
    src/inference/dnn_preprocessor.cpp
    src/gui/panels/model_panel.cpp
    src/gui/panels/model_panel_boundary.cpp
    src/gui/model_images.cpp
    src/gui/clip_view.cpp
    src/gui/model_window.cpp
    src/gui/sound_reader.cpp
    src/gui/sound_view.cpp
    src/gui/pair_scores_view.cpp
    src/gui/panels/studio_debugger_panel.cpp
    src/gui/panels/studio_debugger_panel_layout.cpp
    src/gui/panels/studio_debugger_preparation.cpp
    src/gui/panels/studio_debugger_run_view.cpp
    src/gui/panels/studio_debugger_runtime.cpp
    src/gui/panels/studio_debugger_health.cpp
    src/gui/panels/studio_debugger_replay.cpp
    src/gui/panels/studio_debugger_sample_trace.cpp
    src/gui/panels/studio_debugger_visuals.cpp
    src/gui/panels/studio_debugger_trace.cpp
    src/gui/panels/studio_debugger_live.cpp
    src/gui/panels/studio_debugger_rolling.cpp
    src/gui/panels/studio_debugger_optimizer.cpp
    src/gui/panels/studio_debugger_update.cpp
    src/core/studio_update_presentation.cpp
    src/gui/panels/studio_debugger_layers.cpp
    src/gui/panels/studio_debugger_where_it_looks.cpp
    src/gui/panels/studio_debugger_runs.cpp
    src/gui/panels/studio_debugger_difference.cpp
    src/gui/panels/studio_debugger_top_images.cpp
    src/gui/panels/studio_debugger_contributions.cpp
    src/gui/panels/studio_debugger_items_run.cpp
    src/gui/panels/studio_debugger_embedding.cpp
    src/gui/panels/studio_debugger_unit_weights.cpp
    src/gui/panels/studio_debugger_capture.cpp
    src/gui/panels/layer_capture_controls.cpp
    src/gui/panels/feature_importance_panel.cpp
    src/gui/panels/hyperparam_search_panel.cpp
    src/gui/panels/nas_panel.cpp
    src/core/hyperparam_search.cpp
    src/core/hyperparam_search_presentation.cpp
    src/core/nas_presentation.cpp
    src/core/nas_evaluator.cpp
    src/gui/panels/linear_algebra_panel.cpp
    src/gui/panels/optimization_panel.cpp
    src/gui/panels/utilities_panel.cpp
    src/gui/panels/optimization_plots.cpp
    src/gui/panels/language_model_generation_panel.cpp
    src/gui/panels/speak_panel.cpp
    src/gui/panels/clean_panel.cpp
    src/gui/panels/compare_panel.cpp
    src/gui/panels/language_model_load_dialog.cpp
    src/gui/panels/resume_run_dialog.cpp
    src/core/data_analyzer.cpp
    src/gui/tutorial/tutorial_system.cpp
    src/gui/panels/query_console.cpp
    src/gui/query/cyxql_types.cpp
    src/gui/query/cyxql_lexer.cpp
    src/gui/query/cyxql_parser.cpp
    src/gui/query/cyxql_executor.cpp
    src/gui/query/cyxql_examples.cpp
    src/data/data_table.cpp
    src/data/arrow_data_table.cpp
    src/data/table_text_export.cpp
    src/core/csv_records.cpp
    src/scripting/python_engine.cpp
    src/scripting/python_environment.cpp
    src/scripting/script_manager.cpp
    src/scripting/cell_manager.cpp
    src/gui/panels/output_renderer.cpp
    # Preview system
    src/gui/preview/preview_renderer.cpp
    src/gui/preview/text_preview.cpp
    src/gui/preview/json_tree.cpp
    src/gui/preview/table_preview.cpp
    src/gui/preview/image_preview.cpp
    src/gui/preview/markdown_preview.cpp
    src/gui/preview/hex_preview.cpp
    src/gui/preview/hdf5_preview.cpp
    # ImGuiColorTextEdit (text editor component)
    external/ImGuiColorTextEdit/TextEditor.cpp
    # ImNodes (visual node editor)
    external/imnodes/imnodes.cpp
    src/network/grpc_client.cpp
    src/network/job_manager.cpp
    src/network/p2p_client.cpp
    src/network/weight_download.cpp
    src/network/remote_model_weights.cpp
    src/network/dataset_file_server.cpp
    src/network/cloud_job_datasets.cpp
    src/network/reservation_client.cpp
    src/network/datastream_client.cpp
    src/core/cloud_data_registry.cpp
    src/gui/panels/cloud_browser.cpp
    src/gui/panels/cloud_browser_view.cpp
    src/gui/panels/node_browser_panel.cpp  # Node Browser: KNIME-style node palette
    src/gui/panels/node_info_panel.cpp     # Node Info: Context-sensitive documentation
    src/gui/panels/simulation_monitor_panel.cpp  # Simulation Monitor: the graph run and its Scopes
    src/gui/panels/cloud_dataset_manager.cpp
    src/gui/panels/p2p_training_panel.cpp
    src/gui/panels/p2p_training_panel_recovery.cpp
    src/gui/panels/job_status_panel.cpp
    src/gui/panels/plugin_manager_panel.cpp
    src/gui/theme.cpp
    src/gui/theme_nodes.cpp
    src/gui/theme_dock.cpp
    src/gui/theme_presets.cpp
    src/gui/dock_style.cpp
    src/gui/dock_sidebar.cpp
    src/gui/appearance_settings.cpp
    src/gui/console_palette.cpp
    # Data Studio (Phase 1 Week 1)
    src/gui/data_studio/query_editor.cpp
    src/gui/data_studio/query_editor_render.cpp
    src/gui/data_studio/profile_view.cpp
    src/gui/data_studio/image_profile_view.cpp
    src/gui/data_studio/image_gallery_view.cpp
    src/gui/data_studio/samples_view.cpp
    src/gui/data_studio/sound_gallery_view.cpp
    src/gui/data_studio/sound_profile_view.cpp
    src/gui/data_studio/image_viewer_view.cpp
    src/gui/data_studio/recipe_view.cpp
    src/gui/data_studio/picture_recipe.cpp
    src/gui/data_studio/sound_recipe.cpp
    src/gui/data_studio/leave_out_action.cpp
    src/gui/image_thumbnails.cpp
    src/gui/data_studio/missing_view.cpp
    src/gui/data_studio/explore_tab.cpp
    src/gui/data_studio/transform_step_view.cpp
    src/gui/data_studio/tests_view.cpp
    src/gui/data_studio/time_to_event_view.cpp
    src/gui/data_studio/regression_view.cpp
    src/gui/data_studio/groups_view.cpp
    src/gui/data_studio/plugins_view.cpp
    src/gui/data_studio/projection_view.cpp
    src/gui/data_studio/series_view.cpp
    src/gui/data_studio/forecast_view.cpp
    src/gui/data_studio/signal_view.cpp
    src/gui/data_studio/text_view.cpp
    src/gui/word_map_view.cpp
    src/gui/data_studio/outliers_view.cpp
    src/gui/data_studio/correlation_view.cpp
    src/gui/data_studio/distribution_view.cpp
    src/gui/data_studio/prepare_view.cpp
    src/gui/data_studio/validate_view.cpp
    src/gui/data_studio/publish_view.cpp
    src/gui/data_studio/results_view.cpp
    src/gui/data_studio/test_view.cpp
    src/gui/data_studio/row_errors_view.cpp
    src/gui/data_studio/test_errors_by_value.cpp
    src/gui/data_studio/explore_plots.cpp
    src/gui/data_studio/folds_view.cpp
    src/gui/data_studio/readiness_view.cpp
    src/gui/dashboard/dashboard_window.cpp
    src/gui/dashboard/dashboard_sparse.cpp
    src/gui/dashboard/dashboard_links.cpp
    src/gui/dashboard/samples_card.cpp
    src/gui/data_studio/visualizer.cpp
    src/gui/data_studio/data_studio_panel.cpp
    src/gui/data_studio/data_studio_panel_render.cpp
    # pipeline_executor.cpp moved to src/core/ (Unified Canvas Phase 2)
)

if(CYXWIZ_HAS_PYTHON)
    list(APPEND ENGINE_SOURCES
        src/scripting/scripting_engine.cpp
        src/scripting/language_service.cpp
        src/scripting/variables_service.cpp
        src/scripting/python_sandbox.cpp
    )
else()
    list(APPEND ENGINE_SOURCES
        src/scripting/scripting_engine_stub.cpp
        src/scripting/language_service.cpp
        src/scripting/variables_service.cpp
        src/scripting/python_sandbox_stub.cpp
    )
endif()

set(ENGINE_HEADERS
    src/application.h
    src/auth/auth_client.h
    src/core/project_manager.h
    src/core/engine_config.h
    src/core/window_manager.h
    src/core/data_registry.h
    src/core/data_preview_service.h
    src/core/arrow_dataset.h
    src/core/sparse_feature_dataset.h
    src/core/sparse_feature_dataset_cache.h
    src/core/sparse_feature_dataset_batcher.h
    src/core/duckdb_connector.h
    src/core/pipeline_executor.h  # Unified Canvas Phase 2: Moved from data_studio
    src/core/combine_predictions.h  # Combine Predictions SQL builder (TOFIX274 274.4a)
    src/core/sql_identifier.h  # DuckDB identifier quoting shared by the SQL steps
    src/core/node_metadata.h       # Node Browser: node metadata structures
    src/core/node_metadata_registry.h  # Node Browser: metadata registry
    src/core/texture_manager.h
    src/core/app_activity.h
    src/core/async_task_manager.h
    src/core/runtime_console_commands.h
    src/core/runtime_truth_query.h
    src/core/runtime_log_event.h
    src/core/runtime_log_filter.h
    src/core/runtime_log_inspector.h
    src/core/runtime_log_sink.h
    src/core/runtime_log_store.h
    src/core/large_text_file.h
    src/core/graph_compiler.h
    src/core/bert_encoder_contract.h
    src/core/dataset_batcher.h
    src/core/metric_learning_batch.h
    src/core/metric_learning_graph_contract.h
    src/core/metric_learning_inference_outputs.h
    src/core/metric_learning_metrics.h
    src/core/ner_sequence_builder.h
    src/core/sequence_arrow_batcher.h
    src/core/sequence_model_input.h
    src/core/model_builder.h
    src/core/debug_executor.h
    src/core/debug_model_session.h
    src/core/occlusion.h
    src/core/saliency.h
    src/core/top_images.h
    src/core/dense_contributions.h
    src/core/layer_embedding.h
    src/core/unit_weights.h
    src/core/training_snapshots_presentation.h
    src/core/where_it_looks_presentation.h
    src/core/synthetic_batch.h
    src/core/training_executor.h
    src/core/training_pass.h
    src/core/preference_step.h
    src/core/training_manager.h
    src/core/test_executor.h
    src/core/node_executors/pipeline_operator.h
    src/core/node_executors/pipeline_operator_factory.h
    src/core/node_executors/identity_operator.h
    src/core/node_executors/time_series_window_operator.h
    src/core/node_executors/time_series_segment_operator.h
    src/core/node_executors/time_series_split_operator.h
    src/core/node_executors/differencing_operator.h
    src/core/node_executors/time_series_features_operator.h
    src/core/node_executors/text_tokenizer_operator.h
    src/core/node_executors/text_feature_matrix.h
    src/core/node_executors/tfidf_vectorizer_operator.h
    src/core/node_executors/count_vectorizer_operator.h
    src/core/node_executors/pca_operator.h
    src/core/node_executors/sentiment_analyzer_operator.h
    src/core/node_executors/clustering_operators.h
    src/core/node_executors/tree_classification_utils.h
    src/core/node_executors/tree_model_artifact.h
    src/core/node_executors/decision_tree_model.h
    src/core/node_executors/decision_tree_trainer.h
    src/core/node_executors/decision_tree_operator.h
    src/core/node_executors/random_forest_model.h
    src/core/node_executors/random_forest_trainer.h
    src/core/node_executors/random_forest_operator.h
    src/core/node_executors/gradient_boosting_model.h
    src/core/node_executors/gradient_boosting_trainer.h
    src/core/node_executors/gradient_boosting_operator.h
    src/core/node_executors/gradient_tree_learner.h
    src/core/node_executors/tree_model_predictor_operator.h
    src/core/node_executors/part_scores.h
    src/core/node_executors/signal_processing_operators.h
    src/core/node_executors/regression_operators.h
    src/core/node_executors/hypothesis_test_operator.h
    src/core/node_executors/model_artifact_json_io.h
    src/core/node_executors/regression_model_artifact.h
    src/core/node_executors/classic_model_common.h
    src/core/node_executors/naive_bayes_operator.h
    src/core/node_executors/knn_operator.h
    src/core/node_executors/logistic_regression_operator.h
    src/core/node_executors/svm_operators.h
    src/core/node_executors/cox_model_operator.h
    src/core/node_executors/regression_model_predictor_operator.h
    src/core/node_executors/preprocessing_operators.h
    src/core/node_executors/time_series_analysis_operators.h
    src/core/node_executors/feature_matrix_utils.h
    src/core/node_executors/text_column_utils.h
    src/core/node_executors/ts_column_utils.h
    src/core/prepared_data_cache.h
    src/core/training_input_preparation.h
    src/core/training_input_graph.h
    src/core/fitted_model_step.h
    src/core/table_package.h
    src/core/table_match.h
    src/core/test_manager.h
    src/core/checkpoint_manifest.h
    src/core/checkpoint_payload_io.h
    src/core/training_checkpoint.h
    src/core/graph_run_identity.h
    src/core/resume_run_presentation.h
    src/core/model_format.h
    src/core/model_exporter.h
    src/core/model_importer.h
    src/core/model_converter.h
    src/core/file_dialogs.h
    src/core/formats/cyxmodel_format.h
    src/gui/main_window.h
    src/gui/node_editor.h
    src/gui/node_documentation.h
    src/gui/console.h
    src/gui/console_session_model.h
    src/gui/console_workbench.h
    src/gui/panels/agent_llm_session.h
    src/gui/panels/local_shell_process.h
    src/gui/panels/local_shell_session.h
    src/gui/panels/terminal_buffer.h
    src/gui/viewport.h
    src/gui/properties.h
    src/gui/panel.h
    src/gui/panels/toolbar.h
    src/gui/panels/asset_browser.h
    src/gui/panels/training_dashboard.h
    src/gui/panels/training_plot_panel.h
    src/gui/panels/plot_output_panel.h
    src/gui/panels/python_repl_session.h
    src/gui/panels/script_editor.h
    src/gui/table_grid.h
    src/gui/panels/table_viewer.h
    src/gui/panels/connection_dialog.h
    src/gui/dialogs/python_setup_dialog.h
    src/gui/dialogs/start_page.h
    # Interactive annotation tools (Phase 4)
    src/gui/annotation/annotation_tools.h
    src/gui/panels/task_progress_panel.h
    src/gui/panels/python_node_maker_panel.h
    src/gui/panels/theme_editor.h
    src/gui/panels/monitor_panel.h
    src/gui/panels/pattern_browser.h
    src/gui/panels/export_dialog.h
    src/gui/panels/import_dialog.h
    src/gui/panels/deployment_dialog.h
    src/gui/panels/python_settings_panel.h
    src/network/deployment_client.h
    src/inference/local_http.h
    src/inference/local_inference_server.h
    src/inference/bert_encoder_inference_contract.h
    src/inference/language_model_inference_contract.h
    src/inference/metric_learning_inference_input.h
    src/inference/text_inference_input.h
    # DNN inference (Phase 3)
    src/inference/dnn_preprocessor.h
    src/gui/panels/model_panel.h
    src/gui/model_images.h
    src/gui/panels/feature_importance_panel.h
    src/gui/panels/hyperparam_search_panel.h
    src/gui/panels/nas_panel.h
    src/core/hyperparam_search.h
    src/core/hyperparam_search_presentation.h
    src/core/nas_presentation.h
    src/core/nas_evaluator.h
    src/gui/panels/linear_algebra_panel.h
    src/gui/panels/optimization_panel.h
    src/gui/panels/utilities_panel.h
    src/gui/panels/optimization_plots.h
    src/gui/panels/language_model_generation_panel.h
    src/gui/panels/speak_panel.h
    src/gui/panels/clean_panel.h
    src/gui/panels/compare_panel.h
    src/gui/panels/language_model_load_dialog.h
    src/gui/panels/resume_run_dialog.h
    src/gui/tutorial/tutorial_system.h
    src/gui/panels/query_console.h
    src/gui/patterns/pattern.h
    src/gui/patterns/pattern_library.h
    src/gui/query/cyxql.h
    src/gui/query/cyxql_types.h
    src/gui/query/cyxql_lexer.h
    src/gui/query/cyxql_parser.h
    src/gui/query/cyxql_executor.h
    src/gui/query/cyxql_examples.h
    src/data/data_table.h
    src/scripting/python_engine.h
    src/scripting/script_manager.h
    src/scripting/scripting_engine.h
    src/scripting/python_sandbox.h
    src/scripting/script_output_sink.h
    src/scripting/cell.h
    src/scripting/cell_manager.h
    src/gui/panels/output_renderer.h
    # ImGuiColorTextEdit (text editor component)
    external/ImGuiColorTextEdit/TextEditor.h
    src/network/grpc_client.h
    src/network/job_manager.h
    src/network/p2p_client.h
    src/network/weight_download.h
    src/network/remote_model_weights.h
    src/network/reservation_client.h
    src/network/cloud_dataset_types.h
    src/network/datastream_client.h
    src/core/cloud_data_registry.h
    src/gui/panels/cloud_browser.h
    src/gui/panels/node_browser_panel.h  # Node Browser: KNIME-style node palette
    src/gui/panels/node_info_panel.h     # Node Info: Context-sensitive documentation
    src/gui/panels/cloud_dataset_manager.h
    src/gui/panels/p2p_training_panel.h
    src/gui/panels/job_status_panel.h
    src/gui/theme.h
    src/gui/dock_style.h
    # Data Studio (Phase 1 Week 1)
    src/gui/data_studio/query_editor.h
    src/gui/data_studio/profile_view.h
    src/gui/data_studio/test_view.h
    src/gui/data_studio/row_errors_view.h
    src/gui/data_studio/test_errors_by_value.h
    src/gui/data_studio/explore_plots.h
    src/gui/data_studio/folds_view.h
    src/gui/data_studio/missing_view.h
    src/gui/data_studio/outliers_view.h
    src/gui/data_studio/correlation_view.h
    src/gui/data_studio/distribution_view.h
    src/gui/data_studio/explore_tab.h
    src/gui/data_studio/transform_step_view.h
    src/gui/data_studio/tests_view.h
    src/gui/data_studio/time_to_event_view.h
    src/gui/data_studio/regression_view.h
    src/gui/data_studio/visualizer.h
    src/gui/data_studio/data_studio_panel.h
    # pipeline_executor.h moved to src/core/ (Unified Canvas Phase 2)
    # Preprocessing system
    src/preprocessing/preprocessing_config.h
    # OpenCV Transforms (Phase 1)
    src/preprocessing/morphology_transform.h
    src/preprocessing/blur_transform.h
    src/preprocessing/perspective_transform.h
    src/preprocessing/pyramid_transform.h
    # Image utilities
    src/utils/image_enhancer.h
    src/utils/dataset_analyzer.h
    # Dataset utilities (Phase 2)
    src/utils/segmentation_utils.h
    src/utils/shape_utils.h
    src/utils/labeling_utils.h
)

# Commit shown in Help > About (TOFIX129). Read at configure time.
find_package(Git QUIET)
set(CYXWIZ_GIT_COMMIT "unknown")
if(GIT_FOUND)
    execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                    OUTPUT_VARIABLE CYXWIZ_GIT_COMMIT_OUT
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE CYXWIZ_GIT_RESULT)
    if(CYXWIZ_GIT_RESULT EQUAL 0 AND CYXWIZ_GIT_COMMIT_OUT)
        set(CYXWIZ_GIT_COMMIT "${CYXWIZ_GIT_COMMIT_OUT}")
    endif()
endif()

# ===== OpenCV image steps (TOFIX178 1.3f): ApplyCvImageStep and the classes it
# calls, for the Engine and the tests that prepare image sets =====
add_library(cyxwiz-image-cv STATIC
    src/core/image_cv_steps_apply.cpp
    src/utils/image_enhancer.cpp
    src/preprocessing/blur_transform.cpp
    src/preprocessing/perspective_transform.cpp
    src/preprocessing/pyramid_transform.cpp
)
target_include_directories(cyxwiz-image-cv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cyxwiz-image-cv PUBLIC
    cyxwiz-training-core ${OpenCV_LIBS} spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
set_target_properties(cyxwiz-image-cv PROPERTIES CXX_STANDARD 20)

# A reinforcement learning run without the window (TOFIX273 4n): a graph file
# read as the Engine opens it, the training run and its saved policy. The
# Engine links it, and so does the Python module _cyxwiz_envs, so a script
# trains with the code the dashboard trains with.
add_library(cyxwiz-rl-run STATIC
    src/core/rl/registry_environment_lookup.cpp
    src/core/arrayfire_backend_discovery_isolation.cpp
    src/gui/graph_file.cpp
    src/core/rl/rl_training_run.cpp
    src/core/rl/trained_policy.cpp
    src/core/rl/rl_checkpoint.cpp  # a run's checkpoints: written while it trains, opened to go on
    src/core/rl/policy_evaluation.cpp  # plays policies on chosen conditions, each on the same starts
    src/core/rl/evaluation_report.cpp  # an evaluation as JSON and CSV
    src/core/rl_playback_presentation.cpp
    src/core/rl_evaluate_presentation.cpp  # what the Evaluate tab says
    src/core/rl_keeping_presentation.cpp  # what the screens say about what a run keeps of itself
    src/core/preparation_recipe.cpp  # TOFIX101 package B recipe lowering
    src/core/pattern_browser_presentation.cpp  # TOFIX178 4e the Pattern Browser's model
    src/core/recycle_bin.cpp
    src/gui/subgraph_document.cpp
    src/gui/node_type_import_registry.cpp
    src/gui/patterns/pattern_library.cpp
)
target_include_directories(cyxwiz-rl-run PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(cyxwiz-rl-run PUBLIC cyxwiz-training-core cyxwiz-plugin-host imgui::imgui nlohmann_json::nlohmann_json)
set_target_properties(cyxwiz-rl-run PROPERTIES CXX_STANDARD 20 POSITION_INDEPENDENT_CODE ON)
if(WIN32)
    target_compile_definitions(cyxwiz-rl-run PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

# The Engine's code is compiled once, into cyxwiz-engine-objects. The Engine
# links those objects (all of them, as when it compiled its own sources), and
# cyxwiz-engine-lib archives the same objects for the tests and tools, which
# take only what they use. Everything the Engine's sources need is public here,
# so a test's own sources are compiled with the same features as the code it
# links (TOFIX242 step B).
add_library(cyxwiz-engine-objects OBJECT
    ${ENGINE_SOURCES}
    ${ENGINE_HEADERS}
    src/core/backend_pack_qualification_adapter.cpp
)
# These large translation units exceed the standard COFF section limit in Debug.
if(MSVC)
    set_property(SOURCE src/core/pipeline_executor.cpp src/gui/main_window.cpp
                 APPEND PROPERTY COMPILE_OPTIONS /bigobj)
endif()
add_library(cyxwiz-engine-lib STATIC $<TARGET_OBJECTS:cyxwiz-engine-objects>)
target_link_libraries(cyxwiz-engine-lib INTERFACE cyxwiz-engine-objects)
target_link_libraries(cyxwiz-engine-objects PUBLIC
    cyxwiz-implot3d cyxwiz-runtime-bootstrap cyxwiz-image-cv cyxwiz-rl-run)

add_executable(cyxwiz-engine src/main.cpp)
# A targeted build should provide the same CUDA training kernels as an
# all-targets build. Keep the module optional and loaded only at runtime.
if(TARGET cyxwiz-nvidia-provider)
    add_dependencies(cyxwiz-engine cyxwiz-nvidia-provider)
endif()
target_link_libraries(cyxwiz-engine PRIVATE cyxwiz-engine-objects)
if(WIN32)
    add_dependencies(cyxwiz-engine cyxwiz-runtime-bootstrapper cyxwiz-cli)
endif()

# Include directories
# Use BEFORE to ensure bundled libraries take priority over system-installed versions
target_include_directories(cyxwiz-engine-objects BEFORE PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/external/imnodes
)
# Vendored: its header's warnings are not ours (TOFIX187).
target_include_directories(cyxwiz-engine-objects SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/external/ImGuiColorTextEdit)
target_include_directories(cyxwiz-engine-objects SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/miniaudio)

include(CyxWizInstallerTargets)

# Link libraries
target_link_libraries(cyxwiz-engine-objects PUBLIC
    imgui::imgui
    implot::implot
    glfw
    glad::glad
    OpenGL::GL
    fmt::fmt
    spdlog::spdlog
    nlohmann_json::nlohmann_json
    httplib::httplib
    OpenSSL::SSL
    OpenSSL::Crypto
    cyxwiz-backend
    cyxwiz-protocol
    cyxwiz-plugin-host
    nfd::nfd
    libvterm::vterm
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
)
# cpp-httplib is header-only: every file that includes it must agree on TLS
# support, or the program holds two layouts of the same class (as the
# server node, TOFIX136)
target_compile_definitions(cyxwiz-engine-objects PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)

# Optional: Link HDF5 if found
if(HighFive_FOUND)
    target_link_libraries(cyxwiz-engine-objects PUBLIC HighFive)
    target_compile_definitions(cyxwiz-engine-objects PUBLIC CYXWIZ_HAS_HDF5)
endif()

# Optional: Link OpenCV if found
if(OpenCV_FOUND)
    target_include_directories(cyxwiz-engine-objects PUBLIC ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(cyxwiz-engine-objects PUBLIC ${OpenCV_LIBS})
    target_compile_definitions(cyxwiz-engine-objects PUBLIC CYXWIZ_HAS_OPENCV)
endif()

if(CYXWIZ_ENABLE_TRACY AND Tracy_FOUND)
    target_link_libraries(cyxwiz-engine-objects PUBLIC Tracy::TracyClient)
    target_compile_definitions(cyxwiz-engine-objects PUBLIC CYXWIZ_HAS_TRACY)
endif()

# Linux: keep ArrayFire backends inside the packaged runtime; dlopen is
# defined by the executable so it takes precedence for ArrayFire's loader.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(cyxwiz-engine PRIVATE src/core/arrayfire_load_guard_linux.cpp)
    target_link_options(cyxwiz-engine PRIVATE "LINKER:--export-dynamic-symbol=dlopen")
    target_link_libraries(cyxwiz-engine PRIVATE ${CMAKE_DL_LIBS})
endif()

# Python scripting support (controlled by CYXWIZ_HAS_PYTHON from root CMakeLists.txt)
if(CYXWIZ_HAS_PYTHON)
    target_link_libraries(cyxwiz-engine-objects PUBLIC pybind11::embed)
    target_compile_definitions(cyxwiz-engine-objects PUBLIC CYXWIZ_HAS_PYTHON
        CYXWIZ_PYTHON_LINKED_MINOR=${Python3_VERSION_MINOR})
    message(STATUS "Engine: Python scripting support enabled")
endif()

# Optional: ONNX Export support
if(CYXWIZ_HAS_ONNX_EXPORT)
    find_package(ONNX CONFIG REQUIRED)
    target_link_libraries(cyxwiz-engine-objects PUBLIC ONNX::onnx)
    target_compile_definitions(cyxwiz-engine-objects PUBLIC
        CYXWIZ_HAS_ONNX_EXPORT
        ONNX_ML  # Required for vcpkg ONNX headers
    )
    message(STATUS "Engine: ONNX Export support enabled")
endif()

# Platform-specific settings
if(WIN32)
    # Windows-specific
    target_compile_definitions(cyxwiz-engine-objects PUBLIC
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
    # Link Windows-specific libraries (PDH for CPU metrics in System Monitor,
    # Advapi32 for the Credential Manager in core/credential_store.cpp)
    target_link_libraries(cyxwiz-engine-objects PUBLIC pdh advapi32)
    cyxwiz_windows_resources(cyxwiz-engine DESCRIPTION "CyxWiz Engine" ICON)
    # A windowed application: no console window beside the Engine. Debug
    # builds keep the console for developers. main() stays the entry point.
    if(MSVC)
        target_link_options(cyxwiz-engine PRIVATE
            $<$<NOT:$<CONFIG:Debug>>:/SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup>)
    endif()
    # Set Visual Studio debugger working directory to executable location
    # This ensures resources (fonts, icons) are found when running from VS IDE
    set_target_properties(cyxwiz-engine PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:cyxwiz-engine>"
    )
endif()

if(APPLE)
    # macOS-specific (Security: the Keychain in core/credential_store.cpp)
    target_link_libraries(cyxwiz-engine-objects PUBLIC
        "-framework Cocoa"
        "-framework IOKit"
        "-framework CoreVideo"
        "-framework CoreFoundation"
        "-framework Security"
    )
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(cyxwiz-engine-objects PUBLIC util)
endif()

# The node templates beside the executables (bin/ or bin/<config>/), kept equal
# to the source before the Engine or tool_node_reference_dump builds: the
# resource copy below never removes a template deleted from the source, which
# would put retired nodes into the Engine and into the node reference.
get_property(_cyxwiz_templates_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_cyxwiz_templates_multi_config)
    set(_cyxwiz_templates_dir "${CMAKE_BINARY_DIR}/bin/$<CONFIG>/resources/node_templates")
else()
    set(_cyxwiz_templates_dir "${CMAKE_BINARY_DIR}/bin/resources/node_templates")
endif()
add_custom_target(cyxwiz-node-templates
    COMMAND ${CMAKE_COMMAND} "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/resources/node_templates"
            "-DDEST=${_cyxwiz_templates_dir}" -P "${CMAKE_SOURCE_DIR}/cmake/CyxWizSyncFolder.cmake"
    COMMENT "Syncing node templates..."
    VERBATIM
)
add_dependencies(cyxwiz-engine cyxwiz-node-templates)

# The neural provider modules are loaded at run time, so nothing links them:
# without this, a build of the Engine alone kept an older module beside it.
foreach(_cyxwiz_provider cyxwiz-opencl-provider cyxwiz-nvidia-provider)
    if(TARGET ${_cyxwiz_provider})
        add_dependencies(cyxwiz-engine ${_cyxwiz_provider})
    endif()
endforeach()

# Copy resources to build directory (use cyxwiz-engine's resources, not root)
add_custom_command(TARGET cyxwiz-engine POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_CURRENT_SOURCE_DIR}/resources
    $<TARGET_FILE_DIR:cyxwiz-engine>/resources
    COMMENT "Copying resources..."
)

# Copy only scripts that the Engine exposes at runtime. Repository build,
# dependency setup, and release-maintenance scripts are not runtime assets.
add_custom_command(TARGET cyxwiz-engine POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
    $<TARGET_FILE_DIR:cyxwiz-engine>/scripts
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_SOURCE_DIR}/scripts/startup
    $<TARGET_FILE_DIR:cyxwiz-engine>/scripts/startup
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_SOURCE_DIR}/scripts/templates
    $<TARGET_FILE_DIR:cyxwiz-engine>/scripts/templates
    COMMENT "Copying scripts..."
)

# Copy test data files to build directory
add_custom_command(TARGET cyxwiz-engine POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_SOURCE_DIR}/examples/data/test_data.csv
    $<TARGET_FILE_DIR:cyxwiz-engine>/test_data.csv
    COMMENT "Copying test data files..."
)

# Language intelligence for the Script Editor (TOFIX133 P3, decision D2):
# Jedi, parso and pyflakes ship with the Engine (owner decision 2026-10-02).
# The wheels are unpacked next to the executable whenever they or the
# service change; release packaging copies <exe dir>/python_tools.
get_property(_cyxwiz_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_cyxwiz_multi_config)
    set(_cyxwiz_tools_dir "${CMAKE_BINARY_DIR}/bin/$<CONFIG>/python_tools")
else()
    set(_cyxwiz_tools_dir "${CMAKE_BINARY_DIR}/bin/python_tools")
endif()
file(GLOB _cyxwiz_tool_wheels CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/wheels/*.whl")
set(_cyxwiz_tool_unpack)
foreach(_cyxwiz_wheel IN LISTS _cyxwiz_tool_wheels)
    list(APPEND _cyxwiz_tool_unpack
        COMMAND ${CMAKE_COMMAND} -E chdir "${_cyxwiz_tools_dir}" ${CMAKE_COMMAND} -E tar xf "${_cyxwiz_wheel}")
endforeach()
# What --export-package copies into a package (src/core/table_package.cpp), under
# the Apache licence of the SDK.
set(_cyxwiz_table_package_files
    "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/table_package/predict.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/table_package/prepare.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/table_package/README.in.md"
    "${CMAKE_SOURCE_DIR}/cmake/sdk/LICENSE")
add_custom_command(
    OUTPUT "${_cyxwiz_tools_dir}/.unpacked"
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${_cyxwiz_tools_dir}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_cyxwiz_tools_dir}"
    ${_cyxwiz_tool_unpack}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_intel.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_vars.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_debug.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_capture.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_mpl_backend.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/README.md"
        "${_cyxwiz_tools_dir}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_cyxwiz_tools_dir}/table_package"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${_cyxwiz_table_package_files}
        "${_cyxwiz_tools_dir}/table_package"
    COMMAND ${CMAKE_COMMAND} -E touch "${_cyxwiz_tools_dir}/.unpacked"
    DEPENDS ${_cyxwiz_tool_wheels} ${_cyxwiz_table_package_files}
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_intel.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_vars.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_debug.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_capture.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz_mpl_backend.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/cyxwiz.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/README.md"
    COMMENT "Unpacking the Script Editor's language tools (jedi, parso, pyflakes)"
    VERBATIM
)
add_custom_target(cyxwiz-python-tools ALL DEPENDS "${_cyxwiz_tools_dir}/.unpacked")
add_dependencies(cyxwiz-engine cyxwiz-python-tools)
if(Python3_EXECUTABLE)
    add_test(NAME python_tools_intel
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/tests/test_cyxwiz_intel.py"
                "${_cyxwiz_tools_dir}")
    # Variable Explorer and Data Viewer reader (TOFIX133 P5).
    # Debugger runtime (TOFIX133 P6).
    add_test(NAME python_tools_debug
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/tests/test_cyxwiz_debug.py"
                "${_cyxwiz_tools_dir}")
    add_test(NAME python_tools_vars
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/tests/test_cyxwiz_vars.py"
                "${_cyxwiz_tools_dir}")
    # plt.show() capture through the bundled matplotlib backend (TOFIX134 P5.2).
    add_test(NAME python_tools_capture
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/tests/test_cyxwiz_capture.py"
                "${_cyxwiz_tools_dir}")
    # The matplotlib-like cyxwiz plot API (TOFIX134 P5).
    add_test(NAME python_tools_plot
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python_tools/tests/test_cyxwiz_plot.py"
                "${_cyxwiz_tools_dir}")
endif()

# Copy pycyxwiz Python module to engine directory (built by cyxwiz-backend)
if(TARGET pycyxwiz)
    # Windows loads pycyxwiz.pyd by that name; POSIX keeps the ABI-tagged .so
    # name (pycyxwiz.cpython-312-*.so) that the Engine and packaging expect.
    if(WIN32)
        set(_cyxwiz_pycyxwiz_name "pycyxwiz.pyd")
        # Python prefers the ABI-tagged name: one left beside it would load instead of pycyxwiz.pyd
        add_custom_command(TARGET cyxwiz-engine POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E rm -f "$<TARGET_FILE_DIR:cyxwiz-engine>/$<TARGET_FILE_NAME:pycyxwiz>")
    else()
        set(_cyxwiz_pycyxwiz_name "$<TARGET_FILE_NAME:pycyxwiz>")
    endif()
    add_custom_command(TARGET cyxwiz-engine POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:pycyxwiz>
        $<TARGET_FILE_DIR:cyxwiz-engine>/${_cyxwiz_pycyxwiz_name}
        COMMENT "Copying pycyxwiz Python module..."
    )
    # The SDK and Python library docs (docs/sdk, docs/python) against the code (TOFIX125): the generated reference
    # pages match pycyxwiz and the SDK headers, and the guides' samples run,
    # their excerpts match, their version line is current and links resolve.
    if(Python3_EXECUTABLE)
        add_test(NAME extension_docs_reference
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/docs/generate_extension_reference.py"
                    $<TARGET_FILE_DIR:pycyxwiz> $<TARGET_FILE_DIR:cyxwiz-engine> --check)
        add_test(NAME extension_docs_samples
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/docs/check_extension_docs.py"
                    $<TARGET_FILE_DIR:pycyxwiz> $<TARGET_FILE_DIR:cyxwiz-engine>)
        # The samples compute through pycyxwiz on the test device switch's
        # device: a GPU test (cmake/CyxWizTestDeviceSwitch.cmake).
        set_tests_properties(extension_docs_samples PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    endif()
endif()

# Release installs bundle Python 3.12 under <engine dir>/python and the Engine
# uses it unless another interpreter is configured; source builds use a system
# Python 3.12 or 3.13. Each project creates its own virtual environment in
# <project>/python/.

# ===== Python examples =====

if(CYXWIZ_HAS_PYTHON)
# Install Python examples
install(DIRECTORY python/examples/
    DESTINATION share/cyxwiz/python/examples
    FILES_MATCHING PATTERN "*.py"
)
endif()

# Install
install(TARGETS cyxwiz-engine
    RUNTIME DESTINATION bin
)

install(DIRECTORY resources/
    DESTINATION share/cyxwiz/resources
)

# The test supplies RunHidden so discovery uses deterministic interpreter aliases.
add_executable(test_python_requirements
    tests/test_python_requirements.cpp
    src/core/python_detector.cpp
)

target_include_directories(test_python_requirements PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_python_requirements PRIVATE
    nlohmann_json::nlohmann_json
    spdlog::spdlog
)

set_target_properties(test_python_requirements PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Child processes without a console window =====
add_executable(test_child_process
    tests/test_child_process.cpp
)
target_link_libraries(test_child_process PRIVATE cyxwiz-plugin-host)

set_target_properties(test_child_process PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_child_process COMMAND test_child_process)

# ===== Test: programs a plugin brings =====
add_executable(plugin_program_child tests/plugin_program_child.cpp)
set_target_properties(plugin_program_child PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_plugins/program_child")
add_executable(test_plugin_programs tests/test_plugin_programs.cpp)
target_link_libraries(test_plugin_programs PRIVATE cyxwiz-plugin-host)
target_compile_definitions(test_plugin_programs PRIVATE PROGRAM_CHILD="$<TARGET_FILE:plugin_program_child>")
add_dependencies(test_plugin_programs plugin_program_child)
set_target_properties(test_plugin_programs PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_plugin_programs COMMAND test_plugin_programs)

# ===== Test: Sandbox Timeout =====
# Starts its own interpreter on the Python the build uses.
if(CYXWIZ_HAS_PYTHON AND Python3_EXECUTABLE)
add_executable(test_sandbox_timeout
    tests/test_sandbox_timeout.cpp
    src/scripting/python_sandbox.cpp
)

target_include_directories(test_sandbox_timeout PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_sandbox_timeout PRIVATE
    pybind11::embed
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_sandbox_timeout PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
    target_link_libraries(test_sandbox_timeout PRIVATE psapi)
endif()
target_compile_definitions(test_sandbox_timeout PRIVATE
    CYXWIZ_TEST_PYTHONHOME="${CYXWIZ_TEST_PYTHON_HOME}")

# Set output directory
set_target_properties(test_sandbox_timeout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME sandbox_timeout COMMAND test_sandbox_timeout)
# A watchdog that fails would loop for ever: stop the test instead.
set_tests_properties(sandbox_timeout PROPERTIES TIMEOUT 60)
endif()

# ===== Test: plot source from an Arrow table (TOFIX134 P2) =====
add_executable(test_plot_arrow_source
    tests/test_plot_arrow_source.cpp
)
target_link_libraries(test_plot_arrow_source PRIVATE cyxwiz-engine-lib)
target_include_directories(test_plot_arrow_source PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_plot_arrow_source PRIVATE Arrow::arrow_shared nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_plot_arrow_source PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_plot_arrow_source PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME plot_arrow_source_contract COMMAND test_plot_arrow_source)

# ===== Test: OpenCV Integration =====
# ===== Test: the image types the Engine reads decode through its OpenCV =====
add_executable(test_image_formats tests/test_image_formats.cpp)
target_include_directories(test_image_formats PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_image_formats PRIVATE ${OpenCV_LIBS})
set_target_properties(test_image_formats PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_formats COMMAND test_image_formats)

add_executable(test_opencv_integration
    tests/test_opencv_integration.cpp
)
target_link_libraries(test_opencv_integration PRIVATE cyxwiz-engine-lib)

target_include_directories(test_opencv_integration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_opencv_integration PRIVATE
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_opencv_integration PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_opencv_integration PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Arrow integration (ArrowDataset, DataRegistry, DuckDB on Arrow tables) =====
add_executable(test_arrow_integration
    tests/test_arrow_integration.cpp
)
target_link_libraries(test_arrow_integration PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_arrow_integration PRIVATE cyxwiz-training-core)

target_include_directories(test_arrow_integration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_arrow_integration PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_arrow_integration PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_arrow_integration PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Session query engine (TOFIX134 P3.2) =====
add_executable(test_session_query_engine
    tests/test_session_query_engine.cpp
)
target_link_libraries(test_session_query_engine PRIVATE cyxwiz-engine-lib)
target_include_directories(test_session_query_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_session_query_engine PRIVATE Arrow::arrow_shared Parquet::parquet_shared duckdb spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_session_query_engine PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_session_query_engine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME session_query_engine_contract COMMAND test_session_query_engine)

# ===== Test: Saved query results (TOFIX134 Dashboard loading) =====
add_executable(test_query_result_cache
    tests/test_query_result_cache.cpp
)
target_link_libraries(test_query_result_cache PRIVATE cyxwiz-engine-lib)
target_include_directories(test_query_result_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_query_result_cache PRIVATE Arrow::arrow_shared Parquet::parquet_shared duckdb spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_query_result_cache PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_query_result_cache PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME query_result_cache_contract COMMAND test_query_result_cache)

# ===== Test: Dataset profiler (TOFIX134 P3.5) =====
add_executable(test_dataset_profiler
    tests/test_dataset_profiler.cpp
)
target_link_libraries(test_dataset_profiler PRIVATE cyxwiz-engine-lib)
target_include_directories(test_dataset_profiler PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_dataset_profiler PRIVATE Arrow::arrow_shared Parquet::parquet_shared duckdb spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_dataset_profiler PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_dataset_profiler PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME dataset_profiler_contract COMMAND test_dataset_profiler)

# ===== Test: Data Studio Explore queries (TOFIX129 D1) =====
add_executable(test_data_explore
    tests/test_data_explore.cpp
)
target_link_libraries(test_data_explore PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_explore PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_data_explore PRIVATE Arrow::arrow_shared Parquet::parquet_shared duckdb spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_data_explore PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_data_explore PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME data_explore_contract COMMAND test_data_explore)

# ===== Test: Arrow <-> DataTable (TOFIX148) =====
add_executable(test_arrow_data_table
    tests/test_arrow_data_table.cpp
)
target_link_libraries(test_arrow_data_table PRIVATE cyxwiz-engine-lib)
target_include_directories(test_arrow_data_table PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_arrow_data_table PRIVATE Arrow::arrow_shared spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_arrow_data_table PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_arrow_data_table PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME arrow_data_table_contract COMMAND test_arrow_data_table)

# ===== Test: Table Viewer export text (TOFIX148) =====
add_executable(test_table_text_export
    tests/test_table_text_export.cpp
)
target_link_libraries(test_table_text_export PRIVATE cyxwiz-engine-lib)
target_include_directories(test_table_text_export PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_table_text_export PRIVATE spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_table_text_export PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_table_text_export PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME table_text_export_contract COMMAND test_table_text_export)

# ===== Test: Dashboard runtime (TOFIX134 P3.7) =====
add_executable(test_dashboard_runtime
    tests/test_dashboard_runtime.cpp
)
target_link_libraries(test_dashboard_runtime PRIVATE cyxwiz-engine-lib)
target_include_directories(test_dashboard_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_dashboard_runtime PRIVATE Arrow::arrow_shared Parquet::parquet_shared duckdb spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_dashboard_runtime PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_dashboard_runtime PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME dashboard_runtime_contract COMMAND test_dashboard_runtime)

# ===== Test: Sparse Feature Dataset Contract =====
add_executable(test_sparse_feature_dataset
    tests/test_sparse_feature_dataset.cpp
)
target_link_libraries(test_sparse_feature_dataset PRIVATE cyxwiz-training-core)

target_include_directories(test_sparse_feature_dataset PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_sparse_feature_dataset PRIVATE
    Arrow::arrow_shared
)

if(WIN32)
    target_compile_definitions(test_sparse_feature_dataset PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_sparse_feature_dataset PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Sparse Feature Registry Lifecycle =====
add_executable(test_sparse_feature_registry
    tests/test_sparse_feature_registry.cpp
)
target_link_libraries(test_sparse_feature_registry PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sparse_feature_registry PRIVATE cyxwiz-training-core)

target_include_directories(test_sparse_feature_registry PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_sparse_feature_registry PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    cyxwiz-backend
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_sparse_feature_registry PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_sparse_feature_registry PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Sparse Feature Dataset Cache =====
add_executable(test_sparse_feature_dataset_cache
    tests/test_sparse_feature_dataset_cache.cpp
)
target_link_libraries(test_sparse_feature_dataset_cache PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sparse_feature_dataset_cache PRIVATE cyxwiz-training-core)

target_include_directories(test_sparse_feature_dataset_cache PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_sparse_feature_dataset_cache PRIVATE
    Arrow::arrow_shared
)

if(WIN32)
    target_compile_definitions(test_sparse_feature_dataset_cache PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_sparse_feature_dataset_cache PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Shared Dense/CSR Text Feature Emission =====
add_executable(test_text_feature_matrix
    tests/test_text_feature_matrix.cpp
)
target_link_libraries(test_text_feature_matrix PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_text_feature_matrix PRIVATE cyxwiz-training-core)

target_include_directories(test_text_feature_matrix PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_feature_matrix PRIVATE
    Arrow::arrow_shared
)

if(WIN32)
    target_compile_definitions(test_text_feature_matrix PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_feature_matrix PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Sparse Text Vectorizer Representation Parity =====
add_executable(test_sparse_text_vectorizers
    tests/test_sparse_text_vectorizers.cpp
)
target_link_libraries(test_sparse_text_vectorizers PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sparse_text_vectorizers PRIVATE cyxwiz-training-core)

target_include_directories(test_sparse_text_vectorizers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_sparse_text_vectorizers PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_sparse_text_vectorizers PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_sparse_text_vectorizers PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Sparse Feature Dataset Batcher =====
add_executable(test_sparse_feature_dataset_batcher
    tests/test_sparse_feature_dataset_batcher.cpp
)
target_link_libraries(test_sparse_feature_dataset_batcher PRIVATE cyxwiz-training-core)

target_include_directories(test_sparse_feature_dataset_batcher PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_sparse_feature_dataset_batcher PRIVATE
    Arrow::arrow_shared
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_sparse_feature_dataset_batcher PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_sparse_feature_dataset_batcher PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: ArrayFire Sparse Projection Contract =====
add_executable(test_sparse_arrayfire_projection
    tests/test_sparse_arrayfire_projection.cpp
)

target_link_libraries(test_sparse_arrayfire_projection PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_sparse_arrayfire_projection PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_sparse_arrayfire_projection PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_custom_target(copy_test_sparse_linear_pytorch_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_sparse_arrayfire_projection>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sparse_linear_pytorch.json"
        "$<TARGET_FILE_DIR:test_sparse_arrayfire_projection>/computation_truth_fixtures/sparse_linear_pytorch.json"
    SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sparse_linear_pytorch.json"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/reference/generate_sparse_linear_fixture.py"
    VERBATIM
)
add_dependencies(test_sparse_arrayfire_projection
    copy_test_sparse_linear_pytorch_fixture)

# ===== Test: Debug Executor (Local Debug Mode - Commit 1) =====
# Smoke test for BuildSequentialFromConfig extraction and MakeSyntheticBatch.
# Compiles the extracted files directly so the test does not depend on the
# full engine executable being built.
add_executable(test_debug_executor
    tests/test_debug_executor.cpp
)
target_link_libraries(test_debug_executor PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_debug_executor PRIVATE cyxwiz-training-core)
# The ResNet example's Local Debug (TOFIX178 6.0a) opens it from the source tree.
target_compile_definitions(test_debug_executor PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")

target_include_directories(test_debug_executor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_debug_executor PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui               # graph_compiler.h transitively pulls node_editor.h -> imgui.h
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    OpenSSL::Crypto
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_debug_executor PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_debug_executor PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME debug_executor COMMAND test_debug_executor)

# ===== Test: the training-step memory estimate against the built models and measured steps =====
add_executable(test_model_memory_estimate
    tests/test_model_memory_estimate.cpp
    src/gui/node_type_import_registry.cpp
)
target_link_libraries(test_model_memory_estimate PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile.
if(MSVC)
    target_link_options(test_model_memory_estimate PRIVATE /STACK:4194304)
endif()
set_target_properties(test_model_memory_estimate PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME model_memory_estimate COMMAND test_model_memory_estimate)
# ArrayFire's CPU queue off: the measured peaks repeat.
set_tests_properties(model_memory_estimate PROPERTIES ENVIRONMENT "AF_SYNCHRONOUS_CALLS=1")

# ===== Test: Siamese Backend Smoke =====
add_executable(test_siamese_backend_smoke
    tests/test_siamese_backend_smoke.cpp
)

target_link_libraries(test_siamese_backend_smoke PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_siamese_backend_smoke PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_siamese_backend_smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Metric-Learning Batch Contracts =====
add_executable(test_metric_learning_batch_contracts
    tests/test_metric_learning_batch_contracts.cpp
)

target_include_directories(test_metric_learning_batch_contracts PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_metric_learning_batch_contracts PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_metric_learning_batch_contracts PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_metric_learning_batch_contracts PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Metric-Learning Metrics =====
add_executable(test_metric_learning_metrics
    tests/test_metric_learning_metrics.cpp
)
target_link_libraries(test_metric_learning_metrics PRIVATE cyxwiz-training-core)

target_include_directories(test_metric_learning_metrics PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_metric_learning_metrics PRIVATE
    cyxwiz-backend
)
add_test(NAME metric_learning_metrics COMMAND test_metric_learning_metrics)

if(WIN32)
    target_compile_definitions(test_metric_learning_metrics PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_metric_learning_metrics PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Metric-Learning Inference Outputs =====
add_executable(test_metric_learning_inference_outputs
    tests/test_metric_learning_inference_outputs.cpp
)
target_link_libraries(test_metric_learning_inference_outputs PRIVATE cyxwiz-training-core)

target_include_directories(test_metric_learning_inference_outputs PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_metric_learning_inference_outputs PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_metric_learning_inference_outputs PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_metric_learning_inference_outputs PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Metric-Learning Inference Input Parsing =====
add_executable(test_metric_learning_inference_input
    tests/test_metric_learning_inference_input.cpp
)
target_link_libraries(test_metric_learning_inference_input PRIVATE cyxwiz-engine-lib)

target_include_directories(test_metric_learning_inference_input PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_metric_learning_inference_input PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_metric_learning_inference_input PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_metric_learning_inference_input PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Numeric inference ingress and listener ownership =====
foreach(_inference_test numeric_inference_input inference_server_lifecycle)
    add_executable(test_${_inference_test} tests/test_${_inference_test}.cpp)
    target_link_libraries(test_${_inference_test} PRIVATE cyxwiz-engine-lib)
    target_include_directories(test_${_inference_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    if(WIN32)
        target_compile_definitions(test_${_inference_test} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    endif()
    set_target_properties(test_${_inference_test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME ${_inference_test} COMMAND test_${_inference_test})
    set_tests_properties(${_inference_test} PROPERTIES TIMEOUT 60)
endforeach()
target_link_libraries(test_inference_server_lifecycle PRIVATE cyxwiz-build-info)

# ===== Test: ML Primitive CPU/GPU Coverage Matrix =====
add_executable(test_ml_primitive_coverage_matrix
    tests/test_ml_primitive_coverage_matrix.cpp
)
target_link_libraries(test_ml_primitive_coverage_matrix PRIVATE cyxwiz-training-core)

target_include_directories(test_ml_primitive_coverage_matrix PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_ml_primitive_coverage_matrix PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_ml_primitive_coverage_matrix PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_ml_primitive_coverage_matrix PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Dataset Audit =====
add_executable(test_dataset_audit
    tests/test_dataset_audit.cpp
)
target_link_libraries(test_dataset_audit PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_dataset_audit PRIVATE cyxwiz-training-core)

target_include_directories(test_dataset_audit PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_dataset_audit PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_dataset_audit PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_dataset_audit PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: a pass's loss and metrics summed on the device (TOFIX242 2.2a) =====
add_executable(test_metric_accumulator tests/test_metric_accumulator.cpp)
target_link_libraries(test_metric_accumulator PRIVATE cyxwiz-training-core cyxwiz-backend)
target_compile_features(test_metric_accumulator PRIVATE cxx_std_20)
target_include_directories(test_metric_accumulator PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test_metric_accumulator PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
set_target_properties(test_metric_accumulator PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME metric_accumulator COMMAND test_metric_accumulator)

# Window boundaries, extreme gradients and full parameter parity against PyTorch.
add_executable(test_gradient_window
    tests/test_gradient_window.cpp
    tests/oracle/gradient_window_oracle.cpp
)
target_link_libraries(test_gradient_window PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    nlohmann_json::nlohmann_json)
target_compile_features(test_gradient_window PRIVATE cxx_std_20)
target_include_directories(test_gradient_window PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test_gradient_window PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS
    CYXWIZ_GRADIENT_WINDOW_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures")
set_target_properties(test_gradient_window PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME gradient_window COMMAND test_gradient_window)

# ===== Test: a padded target trains as the masked mean (TOFIX251 251.14), training-core only =====
add_executable(test_masked_regression_training tests/test_masked_regression_training.cpp)
target_link_libraries(test_masked_regression_training PRIVATE cyxwiz-training-core cyxwiz-backend)
target_compile_features(test_masked_regression_training PRIVATE cxx_std_20)
target_include_directories(test_masked_regression_training PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test_masked_regression_training PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
set_target_properties(test_masked_regression_training PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: typed document token windows and Parquet/causal ingress =====
add_executable(test_document_token_windows
    tests/test_document_token_windows.cpp)
target_link_libraries(test_document_token_windows PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_document_token_windows PRIVATE cyxwiz-training-core)
target_compile_features(test_document_token_windows PRIVATE cxx_std_20)
target_include_directories(test_document_token_windows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test_document_token_windows PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_link_libraries(test_document_token_windows PRIVATE Arrow::arrow_shared Parquet::parquet_shared spdlog::spdlog imgui::imgui cyxwiz-backend)
set_target_properties(test_document_token_windows PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Text Tokenizer Operator =====
add_executable(test_text_tokenizer_operator
    tests/test_text_tokenizer_operator.cpp
)
target_link_libraries(test_text_tokenizer_operator PRIVATE cyxwiz-engine-lib)

target_include_directories(test_text_tokenizer_operator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_tokenizer_operator PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_text_tokenizer_operator PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_tokenizer_operator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ByteBPE artifact policy through the existing Arrow pipeline operator.
find_package(Catch2 CONFIG REQUIRED)
add_executable(test_bpe_piece_policy_operator tests/test_bpe_piece_policy_operator.cpp)
target_link_libraries(test_bpe_piece_policy_operator PRIVATE cyxwiz-engine-lib)
target_include_directories(test_bpe_piece_policy_operator PRIVATE src)
target_link_libraries(test_bpe_piece_policy_operator PRIVATE Arrow::arrow_shared
    Parquet::parquet_shared spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json OpenSSL::Crypto cyxwiz-backend
    Catch2::Catch2WithMain)
if(WIN32)
    target_compile_definitions(test_bpe_piece_policy_operator PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_bpe_piece_policy_operator PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Computation Truth - TF-IDF + Loss Parity =====
add_executable(test_computation_truth_tfidf_loss
    tests/computation_truth/test_computation_truth_tfidf_loss.cpp
    src/core/node_executors/tfidf_vectorizer_operator.cpp
    src/core/node_executors/text_feature_matrix.cpp
)
target_link_libraries(test_computation_truth_tfidf_loss PRIVATE cyxwiz-training-core)

target_include_directories(test_computation_truth_tfidf_loss PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_computation_truth_tfidf_loss PRIVATE
    Arrow::arrow_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

set(CYXWIZ_TRAINING_CORE_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/training_core_pytorch.json"
)

add_custom_target(copy_test_computation_truth_tfidf_loss_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_tfidf_loss>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_TRAINING_CORE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_tfidf_loss>/computation_truth_fixtures/training_core_pytorch.json"
    SOURCES "${CYXWIZ_TRAINING_CORE_PYTORCH_FIXTURE}"
    VERBATIM
)

add_dependencies(test_computation_truth_tfidf_loss
    copy_test_computation_truth_tfidf_loss_fixture
)

if(WIN32)
    target_compile_definitions(test_computation_truth_tfidf_loss PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_computation_truth_tfidf_loss PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Computation Truth - Text Vectorizers (sklearn) =====
add_executable(test_computation_truth_text_vectorizers
    tests/computation_truth/test_computation_truth_text_vectorizers.cpp
)
target_link_libraries(test_computation_truth_text_vectorizers PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_computation_truth_text_vectorizers PRIVATE cyxwiz-training-core)

target_include_directories(test_computation_truth_text_vectorizers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_computation_truth_text_vectorizers PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

set(CYXWIZ_TEXT_VECTORIZER_SKLEARN_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/text_vectorizers_sklearn.json"
)

add_custom_target(copy_test_computation_truth_text_vectorizers_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_text_vectorizers>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_TEXT_VECTORIZER_SKLEARN_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_text_vectorizers>/computation_truth_fixtures/text_vectorizers_sklearn.json"
    SOURCES "${CYXWIZ_TEXT_VECTORIZER_SKLEARN_FIXTURE}"
    VERBATIM
)

add_dependencies(test_computation_truth_text_vectorizers
    copy_test_computation_truth_text_vectorizers_fixture
)

if(WIN32)
    target_compile_definitions(test_computation_truth_text_vectorizers PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_computation_truth_text_vectorizers PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Text Vectorizer Fitted-State Persistence =====
add_executable(test_text_vectorizer_fitted_state
    tests/test_text_vectorizer_fitted_state.cpp
)
target_link_libraries(test_text_vectorizer_fitted_state PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_text_vectorizer_fitted_state PRIVATE cyxwiz-training-core)

target_include_directories(test_text_vectorizer_fitted_state PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_vectorizer_fitted_state PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_text_vectorizer_fitted_state PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_vectorizer_fitted_state PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Benchmark: Transformer Execution and Generation Boundaries =====
add_executable(test_transformer_benchmark
    tests/benchmarks/test_transformer_benchmark.cpp)
target_link_libraries(test_transformer_benchmark PRIVATE cyxwiz-training-core)
target_include_directories(test_transformer_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_transformer_benchmark PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_transformer_benchmark PRIVATE NOMINMAX)
endif()
set_target_properties(test_transformer_benchmark PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Benchmark: Recurrent Staged Plan vs Native CPU =====
add_executable(test_recurrent_staged_benchmark
    tests/benchmarks/test_recurrent_staged_benchmark.cpp)
target_include_directories(test_recurrent_staged_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_recurrent_staged_benchmark PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_recurrent_staged_benchmark PRIVATE NOMINMAX)
endif()
set_target_properties(test_recurrent_staged_benchmark PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Attention/Transformer Constructor Contracts =====
add_executable(test_transformer_constructor tests/computation_truth/test_transformer_constructor.cpp)
target_link_libraries(test_transformer_constructor PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_transformer_constructor PRIVATE NOMINMAX)
endif()
set_target_properties(test_transformer_constructor PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Transformer Dropout Gradients and Device Residency =====
add_executable(test_transformer_dropout
    tests/computation_truth/test_transformer_dropout.cpp
)
target_include_directories(test_transformer_dropout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_transformer_dropout PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_transformer_dropout PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_transformer_dropout PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Computation Truth - Transformer Primitive Parity =====
add_executable(test_computation_truth_transformer_primitives
    tests/computation_truth/test_computation_truth_transformer_primitives.cpp
    src/core/transformer_primitive_contracts.cpp
)
target_link_libraries(test_computation_truth_transformer_primitives PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_computation_truth_transformer_primitives PRIVATE cyxwiz-training-core)

target_include_directories(test_computation_truth_transformer_primitives PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_computation_truth_transformer_primitives PRIVATE
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_computation_truth_transformer_primitives PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

if(CYXWIZ_HAS_PYTORCH)
    target_link_libraries(test_computation_truth_transformer_primitives PRIVATE
        ${TORCH_LIBRARIES}
    )
    target_include_directories(test_computation_truth_transformer_primitives PRIVATE
        ${TORCH_INCLUDE_DIRS}
    )
    target_compile_definitions(test_computation_truth_transformer_primitives PRIVATE
        CYXWIZ_HAS_PYTORCH
    )
endif()

set_target_properties(test_computation_truth_transformer_primitives PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Per-sequence log-probabilities (preference step) =====
add_executable(test_sequence_logprob tests/test_sequence_logprob.cpp)
target_link_libraries(test_sequence_logprob PRIVATE cyxwiz-backend)
set_target_properties(test_sequence_logprob PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Language Model Generation Controls =====
add_executable(test_language_model_generation
    tests/test_language_model_generation.cpp
)
target_link_libraries(test_language_model_generation PRIVATE cyxwiz-training-core)

target_sources(test_language_model_generation PRIVATE tests/test_training_generation_preview.cpp)
target_link_libraries(test_language_model_generation PRIVATE spdlog::spdlog nlohmann_json::nlohmann_json)

target_include_directories(test_language_model_generation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_language_model_generation PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_language_model_generation PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_language_model_generation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Language Model Chat (LM Generation panel core, TOFIX159) =====
add_executable(test_language_model_chat
    tests/test_language_model_chat.cpp
)
target_link_libraries(test_language_model_chat PRIVATE cyxwiz-engine-lib)
target_include_directories(test_language_model_chat PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_language_model_chat PRIVATE
    cyxwiz-training-core cyxwiz-backend spdlog::spdlog nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_language_model_chat PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_language_model_chat PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Language Model Inference Contract =====
add_executable(test_language_model_inference_contract
    tests/test_language_model_inference_contract.cpp
)
target_link_libraries(test_language_model_inference_contract PRIVATE cyxwiz-engine-lib)

target_include_directories(test_language_model_inference_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_language_model_inference_contract PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_language_model_inference_contract PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_language_model_inference_contract PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
# ===== Test: Pipeline Operator Configure Reset Semantics =====
add_executable(test_operator_configure_resets
    tests/test_operator_configure_resets.cpp
)
target_link_libraries(test_operator_configure_resets PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_operator_configure_resets PRIVATE cyxwiz-training-core)

target_include_directories(test_operator_configure_resets PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_operator_configure_resets PRIVATE
    Arrow::arrow_shared
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_operator_configure_resets PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_operator_configure_resets PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Time-Series Analysis Operators =====
add_executable(test_time_series_analysis_operators
    tests/test_time_series_analysis_operators.cpp
)
target_link_libraries(test_time_series_analysis_operators PRIVATE cyxwiz-engine-lib)

target_include_directories(test_time_series_analysis_operators PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_time_series_analysis_operators PRIVATE
    Arrow::arrow_shared
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_time_series_analysis_operators PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_time_series_analysis_operators PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Outlier Detector Operator (TOFIX129 D7a G2) =====
add_executable(test_outlier_detector_operator
    tests/test_outlier_detector_operator.cpp
)
target_link_libraries(test_outlier_detector_operator PRIVATE cyxwiz-engine-lib)
target_include_directories(test_outlier_detector_operator PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_outlier_detector_operator PRIVATE cyxwiz-training-core)
target_link_libraries(test_outlier_detector_operator PRIVATE
    Arrow::arrow_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_outlier_detector_operator PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_outlier_detector_operator PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Decision Tree Operator =====
add_executable(test_decision_tree_operator
    tests/test_decision_tree_operator.cpp
)
target_link_libraries(test_decision_tree_operator PRIVATE cyxwiz-engine-lib)

target_include_directories(test_decision_tree_operator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_decision_tree_operator PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_decision_tree_operator PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_decision_tree_operator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Random Forest Operator =====
add_executable(test_random_forest_operator
    tests/test_random_forest_operator.cpp
)
target_link_libraries(test_random_forest_operator PRIVATE cyxwiz-engine-lib)

target_include_directories(test_random_forest_operator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_random_forest_operator PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_random_forest_operator PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_random_forest_operator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Classic ML Operators (TOFIX145 Group C) =====
add_executable(test_classic_ml_operators
    tests/test_classic_ml_operators.cpp
)
target_link_libraries(test_classic_ml_operators PRIVATE cyxwiz-engine-lib)

target_include_directories(test_classic_ml_operators PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_classic_ml_operators PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_classic_ml_operators PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_classic_ml_operators PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_test(NAME classic_ml_operators COMMAND test_classic_ml_operators)

# Word Embeddings node operator (TOFIX152).
add_executable(test_word_embeddings_operator
    tests/test_word_embeddings_operator.cpp
)
target_link_libraries(test_word_embeddings_operator PRIVATE cyxwiz-engine-lib)
target_include_directories(test_word_embeddings_operator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(test_word_embeddings_operator PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    OpenSSL::Crypto
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_word_embeddings_operator PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()
# A fastText .bin from gensim (the pretrained fastText path).
target_compile_definitions(test_word_embeddings_operator PRIVATE
    CYXWIZ_FASTTEXT_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/word_embeddings/small_fasttext.bin"
)
set_target_properties(test_word_embeddings_operator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME word_embeddings_operator COMMAND test_word_embeddings_operator)

# ===== Test: Gradient Boosting Operator =====
add_executable(test_gradient_boosting_operator
    tests/test_gradient_boosting_operator.cpp
)
target_link_libraries(test_gradient_boosting_operator PRIVATE cyxwiz-engine-lib)

target_include_directories(test_gradient_boosting_operator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_gradient_boosting_operator PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_gradient_boosting_operator PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_gradient_boosting_operator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Gradient tree learner on (g, h) (TOFIX274 slice 1) =====
add_executable(test_gradient_tree_learner
    tests/test_gradient_tree_learner.cpp
)
target_link_libraries(test_gradient_tree_learner PRIVATE cyxwiz-engine-lib)
target_include_directories(test_gradient_tree_learner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(test_gradient_tree_learner PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_gradient_tree_learner PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()
set_target_properties(test_gradient_tree_learner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME gradient_tree_learner COMMAND test_gradient_tree_learner)

# ===== Oracle: Gradient Boosting's time-to-event objective (TOFIX274 274.2b2) =====
# CoxRowGradients against PyTorch and GradientBoostingTrainer::FitTimeToEvent
# against xgboost's survival:cox (fixtures/gradient_boosting_time_to_event.json,
# reference/generate_gradient_boosting_time_to_event_fixtures.py). Plain C++ on
# the host: no Engine or backend library is linked. Registered with the oracle
# tests below.
add_executable(test_gradient_boosting_time_to_event
    tests/test_gradient_boosting_time_to_event.cpp
    src/core/cox_model.cpp
    src/core/concordance_index.cpp
    src/core/node_executors/gradient_boosting_model.cpp
    src/core/node_executors/gradient_boosting_trainer.cpp
    src/core/node_executors/gradient_tree_learner.cpp
)
target_include_directories(test_gradient_boosting_time_to_event PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(test_gradient_boosting_time_to_event PRIVATE nlohmann_json::nlohmann_json)
target_compile_definitions(test_gradient_boosting_time_to_event PRIVATE
    CYXWIZ_GRADIENT_BOOSTING_TIME_TO_EVENT_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/gradient_boosting_time_to_event.json")
if(WIN32)
    target_compile_definitions(test_gradient_boosting_time_to_event PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_gradient_boosting_time_to_event PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Decision boundary of the classic models (TOFIX134 decision boundary S1) =====
add_executable(test_decision_boundary_source
    tests/test_decision_boundary_source.cpp
)
target_link_libraries(test_decision_boundary_source PRIVATE cyxwiz-engine-lib)
target_include_directories(test_decision_boundary_source PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_decision_boundary_source PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)
target_compile_definitions(test_decision_boundary_source PRIVATE CYXWIZ_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples")
if(WIN32)
    target_compile_definitions(test_decision_boundary_source PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_decision_boundary_source PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_decision_boundary_source COMMAND test_decision_boundary_source)

# ===== Test: Tree Model Artifact Round Trip =====
add_executable(test_tree_model_artifact
    tests/test_tree_model_artifact.cpp
)
target_link_libraries(test_tree_model_artifact PRIVATE cyxwiz-engine-lib)

target_include_directories(test_tree_model_artifact PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)

target_link_libraries(test_tree_model_artifact PRIVATE
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_tree_model_artifact PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_tree_model_artifact PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Tree Model Predictor Operator =====
add_executable(test_tree_model_predictor_operator
    tests/test_tree_model_predictor_operator.cpp
)
target_link_libraries(test_tree_model_predictor_operator PRIVATE cyxwiz-engine-lib)

target_include_directories(test_tree_model_predictor_operator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_tree_model_predictor_operator PRIVATE
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_tree_model_predictor_operator PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_tree_model_predictor_operator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Pipeline Operator Metadata Drift Guard =====
add_executable(test_pipeline_operator_metadata
    tests/test_pipeline_operator_metadata.cpp
)
target_link_libraries(test_pipeline_operator_metadata PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pipeline_operator_metadata PRIVATE duckdb Parquet::parquet_shared)

target_link_libraries(test_pipeline_operator_metadata PRIVATE cyxwiz-training-core)
# The library lists the data-convert formats with the Engine's HDF5 / XLSX
# flags; this test's own sources must see the same list.
if(TARGET OpenXLSX::OpenXLSX)
    target_compile_definitions(test_pipeline_operator_metadata PRIVATE CYXWIZ_HAS_XLSX)
endif()
if(HighFive_FOUND)
    target_compile_definitions(test_pipeline_operator_metadata PRIVATE CYXWIZ_HAS_HDF5)
    target_link_libraries(test_pipeline_operator_metadata PRIVATE HighFive)
endif()

target_include_directories(test_pipeline_operator_metadata PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/external/imnodes
)

target_link_libraries(test_pipeline_operator_metadata PRIVATE
    Arrow::arrow_shared
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_pipeline_operator_metadata PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_pipeline_operator_metadata PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Registry-Wide Node Contract Gates =====
add_executable(test_node_contract_gates
    tests/test_node_contract_gates.cpp
    tests/node_contract_inventory.cpp
    tests/node_workflow_evidence.cpp
    src/gui/node_editor_nodes.cpp
)
target_link_libraries(test_node_contract_gates PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_node_contract_gates PRIVATE cyxwiz-training-core)

target_include_directories(test_node_contract_gates PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/external/imnodes
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)

target_link_libraries(test_node_contract_gates PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_node_contract_gates PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
        CYXWIZ_NODE_FACTORY_ONLY
        CYXWIZ_TICKET100_REPOSITORY_ROOT="${CMAKE_SOURCE_DIR}"
    )
else()
    target_compile_definitions(test_node_contract_gates PRIVATE
        CYXWIZ_NODE_FACTORY_ONLY
        CYXWIZ_TICKET100_REPOSITORY_ROOT="${CMAKE_SOURCE_DIR}"
    )
endif()

set_target_properties(test_node_contract_gates PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME node_contract_gates COMMAND test_node_contract_gates)

# ===== Tool: the Node reference of the docs =====
# Dumps the node contract inventory plus the palette placement and the Node
# Documentation text as JSON; scripts/docs/generate_node_reference.py turns it
# into docs/reference/nodes, and node_reference_docs fails when those pages
# no longer match the code.
add_executable(tool_node_reference_dump
    tests/tool_node_reference_dump.cpp
    tests/node_contract_inventory.cpp
    tests/node_workflow_evidence.cpp
    src/gui/node_type_import_registry.cpp
    src/gui/node_editor_nodes.cpp
    src/gui/properties_contract.cpp
    src/gui/node_documentation.cpp
    src/gui/ui_tokens.cpp
    src/core/appearance_options.cpp
    src/core/node_palette.cpp
    src/core/preparation_recipe.cpp
)
target_include_directories(tool_node_reference_dump PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/external/imnodes
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(tool_node_reference_dump PRIVATE
    cyxwiz-training-core
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)
target_compile_definitions(tool_node_reference_dump PRIVATE
    CYXWIZ_NODE_FACTORY_ONLY
    CYXWIZ_NODE_REFERENCE_REPOSITORY_ROOT="${CMAKE_SOURCE_DIR}"
)
if(WIN32)
    target_compile_definitions(tool_node_reference_dump PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(tool_node_reference_dump PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
# The registry reads template nodes beside the executable (not the working
# folder): cyxwiz-node-templates puts them there, so a build of only this
# tool still sees every node, and never a template deleted from the source.
add_dependencies(tool_node_reference_dump cyxwiz-node-templates)
if(Python3_EXECUTABLE)
    add_test(NAME node_reference_docs
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/docs/generate_node_reference.py"
                $<TARGET_FILE:tool_node_reference_dump> --check)
endif()

# ===== Tool: the menu and shortcut reference of the docs =====
# Dumps the menu bar model and the shortcut table (core/menu_presentation) as
# JSON; scripts/docs/generate_menu_reference.py turns it into
# docs/reference/menus.md and the tables of docs/reference/shortcuts.md.
add_executable(tool_menu_reference_dump
    tests/tool_menu_reference_dump.cpp
    src/core/menu_presentation.cpp
)
target_include_directories(tool_menu_reference_dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(tool_menu_reference_dump PRIVATE nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(tool_menu_reference_dump PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(tool_menu_reference_dump PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(Python3_EXECUTABLE)
    # docs/reference/menus.md and the shortcut tables match the menu model and the shortcut table.
    add_test(NAME menu_reference_docs
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/docs/generate_menu_reference.py"
                $<TARGET_FILE:tool_menu_reference_dump> --check)
endif()

# ===== Test: Built-in scalar simulation runtime contract =====
add_executable(test_graph_executor_simulation
    tests/test_graph_executor_simulation.cpp
)
target_link_libraries(test_graph_executor_simulation PRIVATE cyxwiz-engine-lib)

target_include_directories(test_graph_executor_simulation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_graph_executor_simulation PRIVATE
    imgui::imgui
    spdlog::spdlog
)

if(WIN32)
    target_compile_definitions(test_graph_executor_simulation PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_graph_executor_simulation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Graph simulation session (Scope history, run / pause / step / stop) =====
add_executable(test_graph_simulation_session
    tests/test_graph_simulation_session.cpp
)
target_link_libraries(test_graph_simulation_session PRIVATE cyxwiz-engine-lib)

target_include_directories(test_graph_simulation_session PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_graph_simulation_session PRIVATE
    imgui::imgui
    spdlog::spdlog
)

if(WIN32)
    target_compile_definitions(test_graph_simulation_session PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_graph_simulation_session PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Graph run commands (toolbar, Simulation menu, Simulation Monitor) =====
add_executable(test_simulation_commands
    tests/test_simulation_commands.cpp
)
target_link_libraries(test_simulation_commands PRIVATE cyxwiz-engine-lib)

target_include_directories(test_simulation_commands PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_simulation_commands PRIVATE
    imgui::imgui
)

if(WIN32)
    target_compile_definitions(test_simulation_commands PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_simulation_commands PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Extension node registry (TOFIX125) =====
add_executable(test_extension_node_registry
    tests/test_extension_node_registry.cpp
)
target_link_libraries(test_extension_node_registry PRIVATE cyxwiz-training-core)

target_include_directories(test_extension_node_registry PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_extension_node_registry PRIVATE
    spdlog::spdlog
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_extension_node_registry PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_extension_node_registry PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: graph code export, GUI-free (TOFIX228 1.5a) =====
add_executable(test_code_export
    tests/test_code_export.cpp
    src/gui/node_type_import_registry.cpp
)
target_link_libraries(test_code_export PRIVATE cyxwiz-training-core)
set_target_properties(test_code_export PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME code_export COMMAND test_code_export)

# ===== Test: Extension node identity and creation (TOFIX125) =====
add_executable(test_extension_node_factory
    tests/test_extension_node_factory.cpp
)
target_link_libraries(test_extension_node_factory PRIVATE cyxwiz-training-core)

target_include_directories(test_extension_node_factory PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_extension_node_factory PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_extension_node_factory PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_extension_node_factory PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: editor presentation of extension nodes (TOFIX125) =====
add_executable(test_extension_node_presentation
    tests/test_extension_node_presentation.cpp
)
target_link_libraries(test_extension_node_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_extension_node_presentation PRIVATE cyxwiz-training-core)
target_include_directories(test_extension_node_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_extension_node_presentation PRIVATE
    imgui::imgui nlohmann_json::nlohmann_json spdlog::spdlog cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_extension_node_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_extension_node_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: model files, code generation and export with extension nodes (TOFIX125 P6) =====
add_executable(test_extension_model_files
    tests/test_extension_model_files.cpp
)
target_link_libraries(test_extension_model_files PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_extension_model_files PRIVATE cyxwiz-training-core)
target_compile_definitions(test_extension_model_files PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
target_include_directories(test_extension_model_files PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_extension_model_files PRIVATE
    Arrow::arrow_shared Parquet::parquet_shared imgui::imgui nlohmann_json::nlohmann_json
    spdlog::spdlog fmt::fmt cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_extension_model_files PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_extension_model_files PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Properties of an installed extension node (TOFIX125 step 2.8) =====
add_executable(test_extension_properties_presentation
    tests/test_extension_properties_presentation.cpp
)
target_link_libraries(test_extension_properties_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_extension_properties_presentation PRIVATE cyxwiz-training-core)
target_include_directories(test_extension_properties_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_extension_properties_presentation PRIVATE
    imgui::imgui nlohmann_json::nlohmann_json spdlog::spdlog cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_extension_properties_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_extension_properties_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: plugins across sessions and what each adds (TOFIX125 steps 2.9-2.10) =====
add_executable(test_plugin_presentation
    tests/test_plugin_presentation.cpp
)
target_link_libraries(test_plugin_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_plugin_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_plugin_presentation PRIVATE nlohmann_json::nlohmann_json)
set_target_properties(test_plugin_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: plugin build fingerprint (TOFIX125 P5 step 5.1) =====
foreach(_fingerprint_kind ok other missing)
    add_library(fingerprint_${_fingerprint_kind}_plugin SHARED tests/plugin_fingerprint_test_plugin.cpp)
    target_link_libraries(fingerprint_${_fingerprint_kind}_plugin PRIVATE cyxwiz-plugin-sdk)
    set_target_properties(fingerprint_${_fingerprint_kind}_plugin PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_plugins/${_fingerprint_kind}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_plugins/${_fingerprint_kind}")
endforeach()
target_compile_definitions(fingerprint_other_plugin PRIVATE FINGERPRINT_TEST_OTHER)
target_compile_definitions(fingerprint_missing_plugin PRIVATE FINGERPRINT_TEST_NO_FINGERPRINT)
add_executable(test_plugin_fingerprint
    tests/test_plugin_fingerprint.cpp
)
target_link_libraries(test_plugin_fingerprint PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_plugin_fingerprint PRIVATE cyxwiz-plugin-host cyxwiz-backend spdlog::spdlog)
target_compile_definitions(test_plugin_fingerprint PRIVATE
    OK_PLUGIN="$<TARGET_FILE:fingerprint_ok_plugin>"
    OTHER_PLUGIN="$<TARGET_FILE:fingerprint_other_plugin>"
    MISSING_PLUGIN="$<TARGET_FILE:fingerprint_missing_plugin>"
    CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
add_dependencies(test_plugin_fingerprint fingerprint_ok_plugin fingerprint_other_plugin fingerprint_missing_plugin)
set_target_properties(test_plugin_fingerprint PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME plugin_fingerprint COMMAND test_plugin_fingerprint)

# ===== Test: how a plugin's environments cross to the Engine, and plugins that are only that (TOFIX262) =====
# One in C, with warnings as errors: the frozen header is a C header
add_library(environment_plugin_c SHARED tests/environment_plugin_c.c)
set_target_properties(environment_plugin_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_compile_options(environment_plugin_c PRIVATE $<IF:$<C_COMPILER_ID:MSVC>,/W4;/WX,-Wall;-Wextra;-Werror>)
if(UNIX)
    target_link_libraries(environment_plugin_c PRIVATE m)
endif()
add_library(environment_plugin_cpp SHARED tests/environment_plugin_cpp.cpp)
target_compile_features(environment_plugin_cpp PRIVATE cxx_std_20)
foreach(_environment_plugin environment_plugin_c environment_plugin_cpp)
    target_include_directories(${_environment_plugin} PRIVATE "${CYXWIZ_PLUGIN_SDK_INCLUDE_DIR}")
    set_target_properties(${_environment_plugin} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_plugins"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_plugins")
endforeach()
# And one whose C++ class the Engine holds, as a plugin with panels or nodes
add_library(environment_plugin_mixed SHARED tests/environment_plugin_mixed.cpp)
target_link_libraries(environment_plugin_mixed PRIVATE cyxwiz-plugin-sdk)
set_target_properties(environment_plugin_mixed PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_plugins"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_plugins")
add_executable(test_plugin_environment_api
    tests/test_plugin_environment_api.cpp
)
target_link_libraries(test_plugin_environment_api PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_plugin_environment_api PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui
    nlohmann_json::nlohmann_json)
target_include_directories(test_plugin_environment_api PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_plugin_environment_api PRIVATE
    C_PLUGIN="$<TARGET_FILE:environment_plugin_c>"
    CPP_PLUGIN="$<TARGET_FILE:environment_plugin_cpp>"
    MIXED_PLUGIN="$<TARGET_FILE:environment_plugin_mixed>")
add_dependencies(test_plugin_environment_api environment_plugin_c environment_plugin_cpp environment_plugin_mixed)
set_target_properties(test_plugin_environment_api PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME plugin_environment_api COMMAND test_plugin_environment_api)

# ===== Test: an installed add-on is checked against its signed inventory before it loads =====
add_executable(test_plugin_pack_load
    tests/test_plugin_pack_load.cpp
    src/plugin/plugin_manager.cpp
    src/plugin/engine_plugin_context.cpp
    src/plugin/plugin_loader.cpp
    src/plugin/environment_only_plugin.cpp
    src/plugin/plugin_pack_trust.cpp
)
target_include_directories(test_plugin_pack_load PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_plugin_pack_load PRIVATE cyxwiz-plugin-host cyxwiz-backend cyxwiz-backend-pack-service
    cyxwiz-runtime-bootstrap OpenSSL::Crypto imgui::imgui spdlog::spdlog nlohmann_json::nlohmann_json)
target_compile_definitions(test_plugin_pack_load PRIVATE OK_PLUGIN="$<TARGET_FILE:fingerprint_ok_plugin>")
add_dependencies(test_plugin_pack_load fingerprint_ok_plugin)
set_target_properties(test_plugin_pack_load PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME plugin_pack_load COMMAND test_plugin_pack_load)

# ===== Test: unloading a plugin removes its registrations (TOFIX125) =====
add_executable(test_plugin_unload_registrations
    tests/test_plugin_unload_registrations.cpp
)
target_link_libraries(test_plugin_unload_registrations PRIVATE cyxwiz-engine-lib)
target_include_directories(test_plugin_unload_registrations PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_plugin_unload_registrations PRIVATE cyxwiz-plugin-host cyxwiz-backend imgui::imgui spdlog::spdlog)
# A plugin whose OnInitialize fails: OnUnload must still run (with its context).
add_library(lifecycle_failing_plugin SHARED tests/plugin_lifecycle_test_plugin.cpp)
target_link_libraries(lifecycle_failing_plugin PRIVATE cyxwiz-plugin-sdk)
set_target_properties(lifecycle_failing_plugin PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/test_plugins/lifecycle/bin>"
    LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/test_plugins/lifecycle/bin>")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/test_plugins/lifecycle/plugin.json" CONTENT "{
    \"id\": \"com.cyxwiz.tests.lifecycle\",
    \"name\": \"Lifecycle test\",
    \"version\": \"1.0.0\",
    \"api_version\": \"1.0.0\",
    \"description\": \"OnInitialize fails\",
    \"permissions\": [],
    \"platforms\": {
        \"windows\": { \"library\": \"bin/$<TARGET_FILE_NAME:lifecycle_failing_plugin>\" },
        \"linux\": { \"library\": \"bin/$<TARGET_FILE_NAME:lifecycle_failing_plugin>\" },
        \"macos\": { \"library\": \"bin/$<TARGET_FILE_NAME:lifecycle_failing_plugin>\" }
    }
}
")
target_compile_definitions(test_plugin_unload_registrations PRIVATE
    LIFECYCLE_PLUGIN_DIR="${CMAKE_BINARY_DIR}/test_plugins/lifecycle")
add_dependencies(test_plugin_unload_registrations lifecycle_failing_plugin image_nodes)
if(WIN32)
    target_compile_definitions(test_plugin_unload_registrations PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_plugin_unload_registrations PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: plugin dataset formats and analytics (TOFIX181) =====
add_executable(test_plugin_data_providers
    tests/test_plugin_data_providers.cpp
)
target_link_libraries(test_plugin_data_providers PRIVATE cyxwiz-engine-lib)
target_include_directories(test_plugin_data_providers PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_plugin_data_providers PRIVATE cyxwiz-plugin-host cyxwiz-backend Arrow::arrow_shared
                      imgui::imgui spdlog::spdlog)
if(WIN32)
    target_compile_definitions(test_plugin_data_providers PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_plugin_data_providers PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_dependencies(test_plugin_data_providers data_formats)
add_test(NAME plugin_data_providers COMMAND test_plugin_data_providers WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")


# ===== Test: Legacy PipelineExecutor operator routing =====
# ===== Test: a plugin dataset format through Data Input's path (TOFIX181) =====
add_executable(test_plugin_data_formats_input
    tests/test_plugin_data_formats_input.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_plugin_data_formats_input PRIVATE cyxwiz-engine-lib)
target_include_directories(test_plugin_data_formats_input PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_plugin_data_formats_input PRIVATE cyxwiz-training-core cyxwiz-plugin-host cyxwiz-backend
    Arrow::arrow_shared Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS}
    imgui::imgui spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_plugin_data_formats_input PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_plugin_data_formats_input PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_dependencies(test_plugin_data_formats_input data_formats)
add_test(NAME plugin_data_formats_input COMMAND test_plugin_data_formats_input WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# ===== Test: Explore > Plugins, its model, the column stream and the example analytic (TOFIX181) =====
add_executable(test_explore_plugins
    tests/test_explore_plugins.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_explore_plugins PRIVATE cyxwiz-engine-lib)
target_include_directories(test_explore_plugins PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_explore_plugins PRIVATE cyxwiz-training-core cyxwiz-plugin-host cyxwiz-backend
    Arrow::arrow_shared Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS}
    imgui::imgui spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_explore_plugins PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_explore_plugins PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_dependencies(test_explore_plugins data_formats)
add_test(NAME explore_plugins COMMAND test_explore_plugins WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_executable(test_pipeline_executor_operator_routing
    tests/test_pipeline_executor_operator_routing.cpp
    tests/test_ordered_text_aggregation.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_pipeline_executor_operator_routing PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pipeline_executor_operator_routing PRIVATE cyxwiz-training-core)

target_include_directories(test_pipeline_executor_operator_routing PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_pipeline_executor_operator_routing PRIVATE
    cyxwiz-backend
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_pipeline_executor_operator_routing PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()
target_compile_definitions(test_pipeline_executor_operator_routing PRIVATE
    CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
)

set_target_properties(test_pipeline_executor_operator_routing PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME pipeline_executor_operator_routing COMMAND test_pipeline_executor_operator_routing)

# ===== Test: Pipeline operator executor/materializer parity =====
# Fitted column transforms (TOFIX129 D2).
add_executable(test_column_transform_operators
    tests/test_column_transform_operators.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_column_transform_operators PRIVATE cyxwiz-engine-lib)
target_include_directories(test_column_transform_operators PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_column_transform_operators PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS} spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_column_transform_operators PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_column_transform_operators PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME column_transform_operators COMMAND test_column_transform_operators)

# Steps learn from the Train rows of a training graph's split (TOFIX178 S0-g3).
add_executable(test_fit_on_train_rows
    tests/test_fit_on_train_rows.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_fit_on_train_rows PRIVATE cyxwiz-engine-lib)
target_include_directories(test_fit_on_train_rows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_fit_on_train_rows PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS} spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_fit_on_train_rows PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_fit_on_train_rows PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME fit_on_train_rows COMMAND test_fit_on_train_rows)

# Combine Predictions: the builder's refusals, pipeline runs worked by hand,
# and the node against pandas (TOFIX274 274.4a).
add_executable(test_combine_predictions
    tests/test_combine_predictions.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_combine_predictions PRIVATE cyxwiz-engine-lib)
target_include_directories(test_combine_predictions PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_combine_predictions PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS} spdlog::spdlog fmt::fmt)
target_compile_definitions(test_combine_predictions PRIVATE
    CYXWIZ_COMBINE_PREDICTIONS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/combine_predictions_pandas.json")
if(WIN32)
    target_compile_definitions(test_combine_predictions PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_combine_predictions PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Fitted state as a graph link (TOFIX253): the State pin, its rules on the
# canvas and at Compile, and fit on Train / apply to Test in a pipeline run.
add_executable(test_fitted_state_link
    tests/test_fitted_state_link.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_fitted_state_link PRIVATE cyxwiz-engine-lib)
target_include_directories(test_fitted_state_link PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_fitted_state_link PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS} spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_fitted_state_link PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
target_compile_definitions(test_fitted_state_link PRIVATE CYXWIZ_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples")
set_target_properties(test_fitted_state_link PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME fitted_state_link COMMAND test_fitted_state_link)

# Normalize from the training rows (TOFIX253 Part B): measured on the Train
# part only, the same values for validation and test, kept with the model.
add_executable(test_normalize_from_training tests/test_normalize_from_training.cpp)
target_include_directories(test_normalize_from_training PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_normalize_from_training PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_normalize_from_training PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_normalize_from_training PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME normalize_from_training COMMAND test_normalize_from_training)

# A new Normalize's Statistics on the graph it joins: Per bin when it reads
# audio (Compile refuses From the training rows there), else the registry's.
add_executable(test_new_node_graph_defaults tests/test_new_node_graph_defaults.cpp)
target_include_directories(test_new_node_graph_defaults PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_new_node_graph_defaults PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_new_node_graph_defaults PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_new_node_graph_defaults PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME new_node_graph_defaults COMMAND test_new_node_graph_defaults)

# The graph's Normalize on raw rows outside training (TOFIX134 S2, TOFIX145
# G48): the same values the table batchers give the model.
add_executable(test_model_input_normalization tests/test_model_input_normalization.cpp)
target_include_directories(test_model_input_normalization PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_model_input_normalization PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_model_input_normalization PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_model_input_normalization PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME model_input_normalization COMMAND test_model_input_normalization)

# The graph's model fingerprint (TOFIX134 S2, D2): plots and positions left out.
add_executable(test_graph_fingerprint tests/test_graph_fingerprint.cpp src/core/graph_fingerprint.cpp
    src/core/graph_topology_utils.cpp)
target_include_directories(test_graph_fingerprint PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_graph_fingerprint PRIVATE nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_graph_fingerprint PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_graph_fingerprint PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME graph_fingerprint COMMAND test_graph_fingerprint)

# The Portfolio Weights step (TOFIX129 D10) against exact KKT solutions.
add_executable(test_portfolio_weights
    tests/test_portfolio_weights.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_portfolio_weights PRIVATE cyxwiz-engine-lib)
target_include_directories(test_portfolio_weights PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_portfolio_weights PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS} spdlog::spdlog fmt::fmt)
target_compile_definitions(test_portfolio_weights PRIVATE
    CYXWIZ_OPTIMIZATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/optimization_truth.json")
if(WIN32)
    target_compile_definitions(test_portfolio_weights PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_portfolio_weights PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME portfolio_weights COMMAND test_portfolio_weights)

# How long the linear-algebra steps take on large tables (TOFIX129 D9): not a check, it prints.
add_executable(bench_linear_steps tests/bench_linear_steps.cpp tests/support/stb_image_impl.cpp)
target_link_libraries(bench_linear_steps PRIVATE cyxwiz-engine-lib)
target_include_directories(bench_linear_steps PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(bench_linear_steps PRIVATE cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared
    Parquet::parquet_shared duckdb nlohmann_json::nlohmann_json ${OpenCV_LIBS} spdlog::spdlog fmt::fmt)
if(WIN32)
    target_link_libraries(bench_linear_steps PRIVATE psapi)
    target_compile_definitions(bench_linear_steps PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(bench_linear_steps PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_pipeline_operator_materializer_parity
    tests/test_pipeline_operator_materializer_parity.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_pipeline_operator_materializer_parity PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pipeline_operator_materializer_parity PRIVATE cyxwiz-training-core)

target_include_directories(test_pipeline_operator_materializer_parity PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_pipeline_operator_materializer_parity PRIVATE
    cyxwiz-backend
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_pipeline_operator_materializer_parity PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_pipeline_operator_materializer_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: DataConvert upstream dataset input =====
add_executable(test_data_convert_pipeline_input
    tests/test_data_convert_pipeline_input.cpp
    tests/test_data_convert_pipeline_reload.cpp
    tests/test_data_input_hdf5_pipeline.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_data_convert_pipeline_input PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_convert_pipeline_input PRIVATE cyxwiz-training-core)
# The HDF5 test reads examples/datasets/metric_blobs.h5, written by h5py.
target_compile_definitions(test_data_convert_pipeline_input PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")

target_include_directories(test_data_convert_pipeline_input PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_data_convert_pipeline_input PRIVATE
    cyxwiz-backend
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_data_convert_pipeline_input PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_data_convert_pipeline_input PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: a pipeline run's datasets are released when its nodes leave the graph (TOFIX160 P2) =====
add_executable(test_pipeline_run_release
    tests/test_pipeline_run_release.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_pipeline_run_release PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pipeline_run_release PRIVATE cyxwiz-training-core)

target_include_directories(test_pipeline_run_release PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_pipeline_run_release PRIVATE
    cyxwiz-backend
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_pipeline_run_release PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_pipeline_run_release PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME pipeline_run_release COMMAND test_pipeline_run_release)

# ===== Test: Make a Python node =====
# The form behind Make a Python node: every starter is valid, Generate and
# Read round-trip each kind and every setting type, validation in plain words.
add_executable(test_python_node_maker
    tests/test_python_node_maker.cpp
)
target_link_libraries(test_python_node_maker PRIVATE cyxwiz-engine-lib)
target_include_directories(test_python_node_maker PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(test_python_node_maker PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
set_target_properties(test_python_node_maker PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME python_node_maker COMMAND test_python_node_maker)

# ===== Test: CyxQL parser =====
# Every example query the Query Console offers parses, and function words
# (type, count, size...) work as aliases and property names.
add_executable(test_cyxql_parser
    tests/test_cyxql_parser.cpp
)
target_link_libraries(test_cyxql_parser PRIVATE cyxwiz-engine-lib)
target_include_directories(test_cyxql_parser PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(test_cyxql_parser PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME cyxql_parser COMMAND test_cyxql_parser)

# ===== Test: Pattern Template Guard =====
add_executable(test_pattern_template_guard
    tests/test_pattern_template_guard.cpp
)
target_link_libraries(test_pattern_template_guard PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pattern_template_guard PRIVATE cyxwiz-training-core)

target_include_directories(test_pattern_template_guard PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_pattern_template_guard PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
)

if(WIN32)
    target_compile_definitions(test_pattern_template_guard PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_pattern_template_guard PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME pattern_template_guard COMMAND test_pattern_template_guard)

# ===== Test: Graph Compiler Deferred Node Guard =====
add_executable(test_graph_compiler_deferred_nodes
    tests/test_graph_compiler_deferred_nodes.cpp
)
target_link_libraries(test_graph_compiler_deferred_nodes PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_graph_compiler_deferred_nodes PRIVATE cyxwiz-training-core)
# main() keeps about 750 KB of compile results on the stack, and the node
# registry is built inside the first Compile (two registration functions use
# about 250 KB each): more than Windows' 1 MB default (0xC00000FD).
if(MSVC)
    target_link_options(test_graph_compiler_deferred_nodes PRIVATE /STACK:4194304)
endif()

target_include_directories(test_graph_compiler_deferred_nodes PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_graph_compiler_deferred_nodes PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_graph_compiler_deferred_nodes PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_graph_compiler_deferred_nodes PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME graph_compiler_deferred_nodes COMMAND test_graph_compiler_deferred_nodes)

# ===== Test: shipped text examples compile with registry pins (TOFIX152) =====
add_executable(test_example_graphs_compile
    tests/test_example_graphs_compile.cpp
)
target_link_libraries(test_example_graphs_compile PRIVATE cyxwiz-engine-lib)
target_include_directories(test_example_graphs_compile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_example_graphs_compile PRIVATE
    cyxwiz-training-core
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
    ${OpenCV_LIBS}
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
    cyxwiz-build-info
)
if(WIN32)
    target_compile_definitions(test_example_graphs_compile PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_example_graphs_compile PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME example_graphs_compile COMMAND test_example_graphs_compile)

# ===== Test: the loss against the model's last operation (TOFIX242 2.7a) =====
add_executable(test_graph_compiler_loss_form tests/test_graph_compiler_loss_form.cpp)
target_link_libraries(test_graph_compiler_loss_form PRIVATE cyxwiz-engine-lib cyxwiz-training-core cyxwiz-backend
    nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
target_include_directories(test_graph_compiler_loss_form PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_link_options(test_graph_compiler_loss_form PRIVATE /STACK:4194304)
endif()
if(WIN32)
    target_compile_definitions(test_graph_compiler_loss_form PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_graph_compiler_loss_form PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME graph_compiler_loss_form COMMAND test_graph_compiler_loss_form)

# ===== Test: the Embedding against the token vocabulary (TOFIX242 2.7e) =====
add_executable(test_text_token_vocabulary tests/test_text_token_vocabulary.cpp)
target_link_libraries(test_text_token_vocabulary PRIVATE cyxwiz-engine-lib cyxwiz-training-core cyxwiz-backend
    Arrow::arrow_shared Parquet::parquet_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
target_include_directories(test_text_token_vocabulary PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_link_options(test_text_token_vocabulary PRIVATE /STACK:4194304)
endif()
if(WIN32)
    target_compile_definitions(test_text_token_vocabulary PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_text_token_vocabulary PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME text_token_vocabulary COMMAND test_text_token_vocabulary)

# ===== Test: the time-to-event target, its checks and batches (TOFIX269 269.1) =====
add_executable(test_time_to_event_target tests/test_time_to_event_target.cpp)
target_link_libraries(test_time_to_event_target PRIVATE cyxwiz-engine-lib cyxwiz-training-core cyxwiz-backend
    Arrow::arrow_shared Parquet::parquet_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
target_include_directories(test_time_to_event_target PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/tests)
if(MSVC)
    target_link_options(test_time_to_event_target PRIVATE /STACK:4194304)
endif()
if(WIN32)
    target_compile_definitions(test_time_to_event_target PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
target_compile_definitions(test_time_to_event_target PRIVATE CYXWIZ_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples")
set_target_properties(test_time_to_event_target PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME time_to_event_target COMMAND test_time_to_event_target)

# ===== Test: labels against the outputs at compile (TOFIX242 2.7c) =====
add_executable(test_graph_compiler_label_width tests/test_graph_compiler_label_width.cpp)
target_link_libraries(test_graph_compiler_label_width PRIVATE cyxwiz-engine-lib cyxwiz-training-core cyxwiz-backend
    Arrow::arrow_shared Parquet::parquet_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
target_include_directories(test_graph_compiler_label_width PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_link_options(test_graph_compiler_label_width PRIVATE /STACK:4194304)
endif()
if(WIN32)
    target_compile_definitions(test_graph_compiler_label_width PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_graph_compiler_label_width PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME graph_compiler_label_width COMMAND test_graph_compiler_label_width)

# ===== Test: Remote job presentation (TOFIX118 P4 GUI) =====
add_executable(test_remote_job_presentation
    tests/test_remote_job_presentation.cpp
)
target_link_libraries(test_remote_job_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_remote_job_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(test_remote_job_presentation PRIVATE
    spdlog::spdlog
    fmt::fmt
)
set_target_properties(test_remote_job_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Where the Engine looks for the CyxCloud gateway (TOFIX164 slice 1d): header-only
add_executable(test_cloud_gateway_address
    tests/test_cloud_gateway_address.cpp
)
target_include_directories(test_cloud_gateway_address PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(test_cloud_gateway_address PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_cloud_gateway_address COMMAND test_cloud_gateway_address)

# One server address: front door or three services (TOFIX168 step 3)
add_executable(test_server_address
    tests/test_server_address.cpp
)
target_link_libraries(test_server_address PRIVATE cyxwiz-protocol)
set_target_properties(test_server_address PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_server_address COMMAND test_server_address)

add_executable(test_server_ca_view
    tests/test_server_ca_view.cpp
)
target_link_libraries(test_server_ca_view PRIVATE cyxwiz-protocol)
set_target_properties(test_server_ca_view PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_server_ca_view COMMAND test_server_ca_view)

# HTTP clients fall back to the next address (cmake/CyxWizHttplib.cmake)
add_executable(test_http_address_fallback
    tests/test_http_address_fallback.cpp
)
target_link_libraries(test_http_address_fallback PRIVATE httplib::httplib)
set_target_properties(test_http_address_fallback PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_http_address_fallback COMMAND test_http_address_fallback)

add_executable(test_server_address_view
    tests/test_server_address_view.cpp
)
target_link_libraries(test_server_address_view PRIVATE cyxwiz-protocol)
set_target_properties(test_server_address_view PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_server_address_view COMMAND test_server_address_view)

# ===== Test: Reservation card presentation (TOFIX118 gaps 5-6) =====
add_executable(test_reservation_presentation
    tests/test_reservation_presentation.cpp
)
target_link_libraries(test_reservation_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_reservation_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
set_target_properties(test_reservation_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Word + POS fusion presentation (TOFIX112) =====
add_executable(test_sequence_fusion_presentation
    tests/test_sequence_fusion_presentation.cpp
)
target_link_libraries(test_sequence_fusion_presentation PRIVATE cyxwiz-training-core)

target_include_directories(test_sequence_fusion_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_sequence_fusion_presentation PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_sequence_fusion_presentation PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_sequence_fusion_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Graph Compiler Causal LM Shape Contract =====
add_executable(test_graph_compiler_causal_lm_shape
    tests/test_graph_compiler_causal_lm_shape.cpp
    tests/test_graph_compile_task.cpp
)
target_link_libraries(test_graph_compiler_causal_lm_shape PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_graph_compiler_causal_lm_shape PRIVATE cyxwiz-training-core)

target_include_directories(test_graph_compiler_causal_lm_shape PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_graph_compiler_causal_lm_shape PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_graph_compiler_causal_lm_shape PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_graph_compiler_causal_lm_shape PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: BERT Encoder Graph And Inference Contracts =====
add_executable(test_bert_encoder_contracts
    tests/test_bert_encoder_contracts.cpp
)
target_link_libraries(test_bert_encoder_contracts PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_bert_encoder_contracts PRIVATE cyxwiz-training-core)
if(CYXWIZ_HAS_ONNX_EXPORT AND CYXWIZ_HAS_ONNX AND TARGET onnxruntime::onnxruntime)
    target_link_libraries(test_bert_encoder_contracts PRIVATE onnxruntime::onnxruntime)
    target_compile_definitions(test_bert_encoder_contracts PRIVATE CYXWIZ_TEST_ONNX_RUNTIME)
endif()

target_include_directories(test_bert_encoder_contracts PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_bert_encoder_contracts PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_bert_encoder_contracts PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_bert_encoder_contracts PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
# ===== Test: Recurrent Backend Placement Preflight =====
add_executable(test_recurrent_backend_placement
    tests/test_recurrent_backend_placement.cpp
)
target_link_libraries(test_recurrent_backend_placement PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_recurrent_backend_placement PRIVATE cyxwiz-training-core)

target_include_directories(test_recurrent_backend_placement PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_recurrent_backend_placement PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_recurrent_backend_placement PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_recurrent_backend_placement PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME recurrent_backend_placement COMMAND test_recurrent_backend_placement)

# ===== Test: Provider routes under Strict (TOFIX232) =====
# Stub providers serve the CPU platform, so it runs on ArrayFire CPU only and
# is registered below with the oracle tests (one cpu entry).
add_executable(test_provider_route
    tests/test_provider_route.cpp
)
target_link_libraries(test_provider_route PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_provider_route PRIVATE
    cyxwiz-training-core
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)
target_include_directories(test_provider_route PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_provider_route PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_provider_route PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Recurrent ArrayFire Profile Smoke =====
add_executable(test_recurrent_af_profile_smoke
    tests/test_recurrent_af_profile_smoke.cpp
)

target_link_libraries(test_recurrent_af_profile_smoke PRIVATE
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_recurrent_af_profile_smoke PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_recurrent_af_profile_smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Tabular Loader Apply Context Guard =====
add_executable(test_tabular_loader_apply_context
    tests/test_tabular_loader_apply_context.cpp
)

target_include_directories(test_tabular_loader_apply_context PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_tabular_loader_apply_context PRIVATE
    imgui::imgui
    cyxwiz-backend
    Arrow::arrow_shared
)

if(WIN32)
    target_compile_definitions(test_tabular_loader_apply_context PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_tabular_loader_apply_context PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Text Loader CSV Preflight =====
add_executable(test_text_loader_csv_preflight
    tests/test_text_loader_csv_preflight.cpp
)
target_link_libraries(test_text_loader_csv_preflight PRIVATE cyxwiz-training-core)

target_include_directories(test_text_loader_csv_preflight PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_loader_csv_preflight PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_text_loader_csv_preflight PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_loader_csv_preflight PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Tensor Reshape Runtime Contract =====
add_executable(test_tensor_reshape_runtime_contract
    tests/test_tensor_reshape_runtime_contract.cpp
)
target_link_libraries(test_tensor_reshape_runtime_contract PRIVATE cyxwiz-training-core)

target_include_directories(test_tensor_reshape_runtime_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_tensor_reshape_runtime_contract PRIVATE
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_tensor_reshape_runtime_contract PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_tensor_reshape_runtime_contract PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Executable Model Wrapper =====
add_executable(test_executable_model_wrapper
    tests/test_executable_model_wrapper.cpp
)
target_link_libraries(test_executable_model_wrapper PRIVATE cyxwiz-training-core)

target_include_directories(test_executable_model_wrapper PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_executable_model_wrapper PRIVATE
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_executable_model_wrapper PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_executable_model_wrapper PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Model State Layout =====
add_executable(test_model_state_layout
    tests/test_model_state_layout.cpp
)
target_link_libraries(test_model_state_layout PRIVATE cyxwiz-training-core)

target_include_directories(test_model_state_layout PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_model_state_layout PRIVATE
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_model_state_layout PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_model_state_layout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Round Update Codec (PyTorch reference fixtures) =====
add_executable(test_round_update_codec
    tests/test_round_update_codec.cpp
)
target_link_libraries(test_round_update_codec PRIVATE cyxwiz-training-core)

target_include_directories(test_round_update_codec PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_round_update_codec PRIVATE
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

target_compile_definitions(test_round_update_codec PRIVATE
    CYXWIZ_ROUND_TRAINING_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/round_training_pytorch.json"
)

if(WIN32)
    target_compile_definitions(test_round_update_codec PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_round_update_codec PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Graph Executable Model =====
add_executable(test_studio_health_presentation tests/test_studio_health_presentation.cpp)
target_include_directories(test_studio_health_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_studio_health_presentation PRIVATE cyxwiz-training-core imgui::imgui
    spdlog::spdlog fmt::fmt cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_studio_health_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_studio_health_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_graph_executable_model
    tests/test_graph_executable_model.cpp
)
target_link_libraries(test_graph_executable_model PRIVATE cyxwiz-training-core)

target_include_directories(test_graph_executable_model PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_graph_executable_model PRIVATE
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_graph_executable_model PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_graph_executable_model PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Text Arrow Materializer =====
add_executable(test_text_arrow_materializer
    tests/test_text_arrow_materializer.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_text_arrow_materializer PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_text_arrow_materializer PRIVATE cyxwiz-training-core)

target_include_directories(test_text_arrow_materializer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_arrow_materializer PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
    duckdb
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
)

if(WIN32)
    target_compile_definitions(test_text_arrow_materializer PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_arrow_materializer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Text Arrow Runtime Training Launch =====
add_executable(test_text_arrow_training_launch
    tests/test_text_arrow_training_launch.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_text_arrow_training_launch PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_text_arrow_training_launch PRIVATE cyxwiz-training-core)

target_include_directories(test_text_arrow_training_launch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${Stb_INCLUDE_DIR}
)

target_link_libraries(test_text_arrow_training_launch PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
    duckdb
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
)

if(WIN32)
    target_compile_definitions(test_text_arrow_training_launch PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_arrow_training_launch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Graph Training Sequence Preflight =====
add_executable(test_graph_training_sequence_preflight
    tests/test_graph_training_sequence_preflight.cpp
)
target_link_libraries(test_graph_training_sequence_preflight PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_graph_training_sequence_preflight PRIVATE duckdb Parquet::parquet_shared)

target_link_libraries(test_graph_training_sequence_preflight PRIVATE cyxwiz-training-core)

target_include_directories(test_graph_training_sequence_preflight PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${Stb_INCLUDE_DIR}
)

target_link_libraries(test_graph_training_sequence_preflight PRIVATE
    cyxwiz-implot3d
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    implot::implot
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_graph_training_sequence_preflight PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_graph_training_sequence_preflight PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# The NER example's prepared data, which test_text_gui_training_launch and
# test_saved_ner_sequence_smoke read where the example's graph names it. It is
# not in the repository: the example's own script makes it, once. A file that is
# there is never made again, it may be the user's from a larger set.
set(_ner_example "${CMAKE_SOURCE_DIR}/examples/cyxgraph/NER")
if(NOT EXISTS "${_ner_example}/generated/ner_sentences.csv")
    if(Python3_EXECUTABLE)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" "${_ner_example}/prepare_ner_demo.py"
            RESULT_VARIABLE _ner_result OUTPUT_QUIET ERROR_VARIABLE _ner_error)
    else()
        set(_ner_result 1)
        set(_ner_error "no Python was found")
    endif()
    if(NOT _ner_result EQUAL 0)
        message(WARNING "The NER example's data was not made, so test_text_gui_training_launch and "
                        "test_saved_ner_sequence_smoke will fail: ${_ner_error}\n"
                        "Run python examples/cyxgraph/NER/prepare_ner_demo.py")
    endif()
endif()

# ===== Test: Text GUI Training Launch Helper =====
add_executable(test_text_gui_training_launch
    tests/test_text_gui_training_launch.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_text_gui_training_launch PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_text_gui_training_launch PRIVATE cyxwiz-training-core)

target_include_directories(test_text_gui_training_launch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${Stb_INCLUDE_DIR}
)

target_link_libraries(test_text_gui_training_launch PRIVATE
    cyxwiz-implot3d
    duckdb
    ${OpenCV_LIBS}
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    implot::implot
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_text_gui_training_launch PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_gui_training_launch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel Sequence Assets =====
add_executable(test_cyxmodel_sequence_assets
    tests/test_cyxmodel_sequence_assets.cpp
)
target_link_libraries(test_cyxmodel_sequence_assets PRIVATE cyxwiz-engine-lib)

target_include_directories(test_cyxmodel_sequence_assets PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_sequence_assets PRIVATE
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_sequence_assets PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_sequence_assets PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel Generation Metadata =====
add_executable(test_cyxmodel_generation_metadata
    tests/test_cyxmodel_generation_metadata.cpp
)
target_link_libraries(test_cyxmodel_generation_metadata PRIVATE cyxwiz-engine-lib)

target_include_directories(test_cyxmodel_generation_metadata PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_generation_metadata PRIVATE
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_generation_metadata PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_generation_metadata PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel Exporter Generation Metadata =====
add_executable(test_cyxmodel_exporter_generation_metadata
    tests/test_cyxmodel_exporter_generation_metadata.cpp
)
target_link_libraries(test_cyxmodel_exporter_generation_metadata PRIVATE cyxwiz-engine-lib)

target_include_directories(test_cyxmodel_exporter_generation_metadata PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_exporter_generation_metadata PRIVATE
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_exporter_generation_metadata PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_exporter_generation_metadata PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel LayerNorm Graph Round Trip =====
add_executable(test_cyxmodel_layernorm_roundtrip
    tests/test_cyxmodel_layernorm_roundtrip.cpp
)
target_link_libraries(test_cyxmodel_layernorm_roundtrip PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cyxmodel_layernorm_roundtrip PRIVATE cyxwiz-training-core)
if(CYXWIZ_HAS_ONNX_EXPORT AND CYXWIZ_HAS_ONNX AND TARGET onnxruntime::onnxruntime)
    target_link_libraries(test_cyxmodel_layernorm_roundtrip PRIVATE onnxruntime::onnxruntime)
    target_compile_definitions(test_cyxmodel_layernorm_roundtrip PRIVATE CYXWIZ_TEST_ONNX_RUNTIME)
endif()

target_include_directories(test_cyxmodel_layernorm_roundtrip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_layernorm_roundtrip PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_layernorm_roundtrip PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_layernorm_roundtrip PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel MultiHeadAttention Graph Round Trip =====
add_executable(test_cyxmodel_mha_roundtrip
    tests/test_cyxmodel_mha_roundtrip.cpp
)
target_link_libraries(test_cyxmodel_mha_roundtrip PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cyxmodel_mha_roundtrip PRIVATE cyxwiz-training-core)

target_include_directories(test_cyxmodel_mha_roundtrip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_mha_roundtrip PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_mha_roundtrip PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_mha_roundtrip PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel TransformerEncoder Graph Round Trip =====
add_executable(test_cyxmodel_transformer_encoder_roundtrip
    tests/test_cyxmodel_transformer_encoder_roundtrip.cpp
)
target_link_libraries(test_cyxmodel_transformer_encoder_roundtrip PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cyxmodel_transformer_encoder_roundtrip PRIVATE cyxwiz-training-core)

target_include_directories(test_cyxmodel_transformer_encoder_roundtrip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_transformer_encoder_roundtrip PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_transformer_encoder_roundtrip PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_transformer_encoder_roundtrip PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel TransformerDecoder Graph Round Trip =====
add_executable(test_cyxmodel_transformer_decoder_roundtrip
    tests/test_cyxmodel_transformer_decoder_roundtrip.cpp
)
target_link_libraries(test_cyxmodel_transformer_decoder_roundtrip PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cyxmodel_transformer_decoder_roundtrip PRIVATE cyxwiz-training-core)

target_include_directories(test_cyxmodel_transformer_decoder_roundtrip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_transformer_decoder_roundtrip PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_transformer_decoder_roundtrip PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_transformer_decoder_roundtrip PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: CyxModel Causal LM Generation Round Trip =====
add_executable(test_cyxmodel_causal_lm_generation_roundtrip
    tests/test_cyxmodel_causal_lm_generation_roundtrip.cpp
)
target_link_libraries(test_cyxmodel_causal_lm_generation_roundtrip PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cyxmodel_causal_lm_generation_roundtrip PRIVATE cyxwiz-training-core)

target_include_directories(test_cyxmodel_causal_lm_generation_roundtrip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cyxmodel_causal_lm_generation_roundtrip PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cyxmodel_causal_lm_generation_roundtrip PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_cyxmodel_causal_lm_generation_roundtrip PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Saved NER Sequence Smoke =====
add_executable(test_saved_ner_sequence_smoke
    tests/test_saved_ner_sequence_smoke.cpp
)
target_link_libraries(test_saved_ner_sequence_smoke PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_saved_ner_sequence_smoke PRIVATE cyxwiz-training-core)

target_include_directories(test_saved_ner_sequence_smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_saved_ner_sequence_smoke PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_saved_ner_sequence_smoke PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
else()
endif()

# ===== Tool: compile saved .cyxgraph files headlessly (issues + training recipe) =====
add_executable(cyxwiz-graph-compile-check
    tests/tool_graph_compile_check.cpp
    # Pattern templates are read as the Engine opens them (TOFIX233 A1).
)
target_link_libraries(cyxwiz-graph-compile-check PRIVATE cyxwiz-engine-lib)
target_link_libraries(cyxwiz-graph-compile-check PRIVATE cyxwiz-training-core)

target_include_directories(cyxwiz-graph-compile-check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(cyxwiz-graph-compile-check PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(cyxwiz-graph-compile-check PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
else()
endif()

# ===== Tool: out-of-core baseline benchmark (TOFIX154) =====
add_executable(cyxwiz-bench-out-of-core
    tests/tool_bench_out_of_core.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(cyxwiz-bench-out-of-core PRIVATE cyxwiz-engine-lib)
target_include_directories(cyxwiz-bench-out-of-core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(cyxwiz-bench-out-of-core PRIVATE
    cyxwiz-training-core
    cyxwiz-backend
    Arrow::arrow_shared
    Parquet::parquet_shared
    duckdb
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
)
if(WIN32)
    target_compile_definitions(cyxwiz-bench-out-of-core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(cyxwiz-bench-out-of-core PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Device-resident training features give the host batches exactly (TOFIX178 S0-b).
add_executable(test_arrow_batcher_resident tests/test_arrow_batcher_resident.cpp)
target_include_directories(test_arrow_batcher_resident PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(test_arrow_batcher_resident PRIVATE
    cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_arrow_batcher_resident PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_arrow_batcher_resident PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Feature values do not depend on the table's chunking, for every numeric type (TOFIX223 0.1).
add_executable(test_arrow_batcher_chunking tests/test_arrow_batcher_chunking.cpp)
target_include_directories(test_arrow_batcher_chunking PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(test_arrow_batcher_chunking PRIVATE
    cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_arrow_batcher_chunking PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_arrow_batcher_chunking PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# A batcher refuses what it cannot train on: no empty batch for an error, no
# all-zero target row for a label outside the width (TOFIX223 0.2, 0.4).
add_executable(test_batcher_refusals tests/test_batcher_refusals.cpp)
target_include_directories(test_batcher_refusals PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(test_batcher_refusals PRIVATE
    cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_batcher_refusals PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_batcher_refusals PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Each padded row's real tokens (TOFIX242 2.5d): Batch::lengths from a Text
# Tokenizer's table in memory and on disk and from token sequences; rows
# padded at the front or inside refused, rows of pads only read as one.
add_executable(test_token_lengths tests/test_token_lengths.cpp)
target_include_directories(test_token_lengths PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(test_token_lengths PRIVATE
    cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_token_lengths PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_token_lengths PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME batcher_refusals COMMAND test_batcher_refusals)

# Training data-path benchmark (TOFIX178 S0-a): batch preparation vs the model step.
add_executable(cyxwiz-bench-training-data tests/tool_bench_training_data.cpp)
target_include_directories(cyxwiz-bench-training-data PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(cyxwiz-bench-training-data PRIVATE
    cyxwiz-training-core cyxwiz-backend Arrow::arrow_shared nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(cyxwiz-bench-training-data PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(cyxwiz-bench-training-data PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Properties AS COMPILED card (TOFIX123) =====
# ===== Test: the audio screens' words: formats, clip modes, Normalize, What it does (TOFIX251 251.7) =====
add_executable(test_audio_input_presentation
    tests/test_audio_input_presentation.cpp
)
target_link_libraries(test_audio_input_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_input_presentation PRIVATE cyxwiz-training-core)
target_include_directories(test_audio_input_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(test_audio_input_presentation PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_audio_input_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_audio_input_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME audio_input_presentation COMMAND test_audio_input_presentation)

add_executable(test_compiled_node_presentation
    tests/test_compiled_node_presentation.cpp
)
target_link_libraries(test_compiled_node_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_compiled_node_presentation PRIVATE cyxwiz-training-core)

target_include_directories(test_compiled_node_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_compiled_node_presentation PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_compiled_node_presentation PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
else()
endif()

set_target_properties(test_compiled_node_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
# Reads examples/cyxgraph/NER from the repository.
add_test(NAME compiled_node_presentation COMMAND test_compiled_node_presentation
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# ===== Test: the Model window's Summary against PyTorch (TOFIX129 D11) =====
add_executable(test_model_summary_presentation
    tests/test_model_summary_presentation.cpp
)
target_link_libraries(test_model_summary_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_model_summary_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_model_summary_presentation PRIVATE
    cyxwiz-training-core
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_model_summary_presentation PRIVATE
    CYXWIZ_MODEL_SUMMARY_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/model_summary_pytorch.json"
)
if(WIN32)
    target_compile_definitions(test_model_summary_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_model_summary_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME model_summary_pytorch_parity COMMAND test_model_summary_presentation)

# ===== Test: the Info panel's "How it works" for the Cyx Transformer Decoder (TOFIX249) =====
# Steps, captions and facts from the node's settings; the weight counts are
# checked against the Engine's own decoder layer.
add_executable(test_node_explainer_cyx_decoder
    tests/test_node_explainer_cyx_decoder.cpp
    src/core/node_explainer_cyx_decoder.cpp
)
target_include_directories(test_node_explainer_cyx_decoder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_node_explainer_cyx_decoder PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_node_explainer_cyx_decoder PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_node_explainer_cyx_decoder PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME node_explainer_cyx_decoder COMMAND test_node_explainer_cyx_decoder)

# ===== Test: the Model window's Explain against PyTorch (TOFIX129 D11) =====
add_executable(test_model_explain
    tests/test_model_explain.cpp
)
target_link_libraries(test_model_explain PRIVATE cyxwiz-engine-lib)
target_include_directories(test_model_explain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_model_explain PRIVATE
    cyxwiz-training-core
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_model_explain PRIVATE
    CYXWIZ_MODEL_EXPLAIN_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/model_explain_pytorch.json"
)
if(WIN32)
    target_compile_definitions(test_model_explain PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_model_explain PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME model_explain_pytorch_parity COMMAND test_model_explain)

# ===== Test: ML readiness for image datasets (TOFIX178 1.5) =====
add_executable(test_image_split_presentation
    tests/test_image_split_presentation.cpp
)
target_link_libraries(test_image_split_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_image_split_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_image_split_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_split_presentation COMMAND test_image_split_presentation)

# ===== Test: live compile recounts parameters after training (TOFIX123/TOFIX125) =====
add_executable(test_live_graph_compile
    tests/test_live_graph_compile.cpp
)
target_link_libraries(test_live_graph_compile PRIVATE cyxwiz-engine-lib)
target_include_directories(test_live_graph_compile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_live_graph_compile PRIVATE
    cyxwiz-training-core
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_live_graph_compile PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_live_graph_compile PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME live_graph_compile COMMAND test_live_graph_compile)

# ===== Test: compile report, blocked training, memory risk (TOFIX129 B3) =====
add_executable(test_data_input_presentation
    tests/test_data_input_presentation.cpp
)
target_link_libraries(test_data_input_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_input_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_data_input_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_data_input_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME data_input_presentation COMMAND test_data_input_presentation)

# ===== Test: the Data Input dialog's CyxCloud source panel (TOFIX164 4b) =====
add_executable(test_cloud_source_presentation
    tests/test_cloud_source_presentation.cpp
)
target_link_libraries(test_cloud_source_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_cloud_source_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_cloud_source_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_cloud_source_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME cloud_source_presentation COMMAND test_cloud_source_presentation)

# ===== Test: files from Kaggle and Hugging Face: the download against a server
# on this computer, the providers' answers, unpacking (TOFIX268) =====
add_executable(test_https_download
    tests/test_https_download.cpp
)
target_link_libraries(test_https_download PRIVATE cyxwiz-engine-lib)
target_include_directories(test_https_download PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_https_download PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_https_download PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME https_download COMMAND test_https_download)
set_tests_properties(https_download PROPERTIES TIMEOUT 120)

add_executable(test_hub_datasets
    tests/test_hub_datasets.cpp
)
target_link_libraries(test_hub_datasets PRIVATE cyxwiz-engine-lib)
target_include_directories(test_hub_datasets PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_hub_datasets PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_hub_datasets PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME hub_datasets COMMAND test_hub_datasets)

add_executable(test_hub_download
    tests/test_hub_download.cpp
)
target_link_libraries(test_hub_download PRIVATE cyxwiz-engine-lib)
target_include_directories(test_hub_download PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_hub_download PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_hub_download PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME hub_download COMMAND test_hub_download)
set_tests_properties(hub_download PROPERTIES TIMEOUT 120)

add_executable(test_hub_source_presentation
    tests/test_hub_source_presentation.cpp
)
target_link_libraries(test_hub_source_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_hub_source_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_hub_source_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_hub_source_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME hub_source_presentation COMMAND test_hub_source_presentation)

add_executable(test_archive_extract
    tests/test_archive_extract.cpp
)
target_link_libraries(test_archive_extract PRIVATE cyxwiz-engine-lib)
target_include_directories(test_archive_extract PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_archive_extract PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_archive_extract PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME archive_extract COMMAND test_archive_extract)

# Not a test: a developer's try of a real provider, with the code the tests
# above run against a server on this computer.
add_executable(tool_dataset_download
    tests/tool_dataset_download.cpp
)
target_link_libraries(tool_dataset_download PRIVATE cyxwiz-engine-lib)
target_include_directories(tool_dataset_download PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(tool_dataset_download PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(tool_dataset_download PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_credential_store
    tests/test_credential_store.cpp
)
target_link_libraries(test_credential_store PRIVATE cyxwiz-engine-lib)
target_include_directories(test_credential_store PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_credential_store PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_credential_store PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME credential_store COMMAND test_credential_store)

add_executable(test_data_sources_presentation
    tests/test_data_sources_presentation.cpp
)
target_link_libraries(test_data_sources_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_sources_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_data_sources_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_data_sources_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME data_sources_presentation COMMAND test_data_sources_presentation)
# ===== Test: the Cloud Browser's words and rules =====
add_executable(test_cloud_datasets_presentation
    tests/test_cloud_datasets_presentation.cpp
)
target_link_libraries(test_cloud_datasets_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_cloud_datasets_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_cloud_datasets_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_cloud_datasets_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME cloud_datasets_presentation COMMAND test_cloud_datasets_presentation)
set_tests_properties(cloud_datasets_presentation PROPERTIES TIMEOUT 30)

# The Cloud Browser itself, against a gateway and an account server on the
# loopback address; it draws into an ImGui context without a window.
add_executable(test_cloud_browser
    tests/test_cloud_browser.cpp
    tests/support/cloud_gateway_fixture.h
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_cloud_browser PRIVATE cyxwiz-engine-lib httplib::httplib)
target_include_directories(test_cloud_browser PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_definitions(test_cloud_browser PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
if(WIN32)
    target_compile_definitions(test_cloud_browser PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_cloud_browser PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME cloud_browser COMMAND test_cloud_browser)
set_tests_properties(cloud_browser PROPERTIES TIMEOUT 60)

# The existing GUI ownership paths, against an isolated loopback RPC fixture.
add_executable(test_cloud_lifetimes
    tests/test_cloud_lifetimes.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_cloud_lifetimes PRIVATE cyxwiz-engine-lib)
target_include_directories(test_cloud_lifetimes PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_cloud_lifetimes PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_cloud_lifetimes PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME cloud_lifetimes COMMAND test_cloud_lifetimes)
set_tests_properties(cloud_lifetimes PROPERTIES TIMEOUT 30)

add_executable(test_auth_refresh_order tests/test_auth_refresh_order.cpp)
target_link_libraries(test_auth_refresh_order PRIVATE cyxwiz-engine-lib httplib::httplib)
target_include_directories(test_auth_refresh_order PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test_auth_refresh_order PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
if(WIN32)
    target_compile_definitions(test_auth_refresh_order PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_auth_refresh_order PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME auth_refresh_order COMMAND test_auth_refresh_order)
set_tests_properties(auth_refresh_order PROPERTIES TIMEOUT 30)

# Real JobManager stream callbacks, driven without sockets or a GUI (TOFIX254 B19).
add_executable(test_job_manager_updates
    tests/test_job_manager_updates.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_job_manager_updates PRIVATE cyxwiz-engine-lib)
target_include_directories(test_job_manager_updates PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_job_manager_updates PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_job_manager_updates PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME job_manager_updates COMMAND test_job_manager_updates)
set_tests_properties(job_manager_updates PROPERTIES TIMEOUT 30)

add_executable(test_network_worker_lifecycle
    tests/test_network_worker_lifecycle.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_network_worker_lifecycle PRIVATE cyxwiz-engine-lib cyxwiz-protocol)
target_include_directories(test_network_worker_lifecycle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_network_worker_lifecycle PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_network_worker_lifecycle PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME network_worker_lifecycle COMMAND test_network_worker_lifecycle)
set_tests_properties(network_worker_lifecycle PROPERTIES TIMEOUT 30)

add_executable(test_weight_download tests/test_weight_download.cpp)
target_link_libraries(test_weight_download PRIVATE cyxwiz-engine-lib cyxwiz-protocol)
target_include_directories(test_weight_download PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_weight_download PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_weight_download PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME weight_download COMMAND test_weight_download)
set_tests_properties(weight_download PROPERTIES TIMEOUT 30)

add_executable(test_remote_model_weights tests/test_remote_model_weights.cpp)
target_link_libraries(test_remote_model_weights PRIVATE cyxwiz-engine-lib)
target_include_directories(test_remote_model_weights PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_remote_model_weights PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_remote_model_weights PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME remote_model_weights COMMAND test_remote_model_weights)
set_tests_properties(remote_model_weights PROPERTIES TIMEOUT 30)

# ===== Test: jobs on the active model take turns (Explain, Feature Importance, generation) =====
add_executable(test_active_model_use
    tests/test_active_model_use.cpp
)
target_link_libraries(test_active_model_use PRIVATE cyxwiz-engine-lib)
target_include_directories(test_active_model_use PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_active_model_use PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_active_model_use PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME active_model_use COMMAND test_active_model_use)

# ===== Test: seeded draws that are the same on every compiler and OS (TOFIX205) =====
add_executable(test_portable_random
    tests/test_portable_random.cpp
)
target_include_directories(test_portable_random PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
if(WIN32)
    target_compile_definitions(test_portable_random PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_portable_random PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME portable_random COMMAND test_portable_random)

# ===== Test: seeded ArrayFire draws that are the same on every device (TOFIX205) =====
add_executable(test_device_random
    tests/computation_truth/test_device_random.cpp
)
target_include_directories(test_device_random PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src
)
target_link_libraries(test_device_random PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_device_random PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_device_random PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
# Every draw in the Engine, backend and server node source is one of the
# portable ones above (std::shuffle, std distributions, rand, af::randn and
# non-Philox engines differ between platforms or devices).
if(Python3_EXECUTABLE)
    add_test(NAME random_sources_check
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_random_sources.py" "${CMAKE_SOURCE_DIR}")
    # ArrayFire state carried from one training step to the next (running
    # statistics, optimizer state, accumulators) is evaluated where it is
    # updated, and no af::eval takes two or more arrays (use EvalArrays).
    add_test(NAME carried_state_eval_check
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_carried_state_eval.py" "${CMAKE_SOURCE_DIR}")
    # Every test obeys the one test device switch (CYXWIZ_TEST_ARRAYFIRE_BACKEND,
    # cmake/CyxWizTestDeviceSwitch.cmake): every test folder adds it, only the
    # switch reads it, and the C++ and Python switches hide the same GPU stacks.
    add_test(NAME test_device_switch_check
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_test_device_switch.py" "${CMAKE_SOURCE_DIR}")
    # Every icon macro (icons.h and the node icon pack headers) draws the glyph
    # its comment names in its font file; skipped where fontTools is missing.
    add_test(NAME icon_headers_check
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_icon_headers.py" "${CMAKE_SOURCE_DIR}")
    set_tests_properties(icon_headers_check PROPERTIES SKIP_RETURN_CODE 77)
    # The backend and the Engine do not link FFTW (GPL): the Fourier transforms
    # run on ArrayFire. Reads what each binary loads and imports (dumpbin beside
    # the MSVC linker, objdump/nm or otool/nm elsewhere); skipped without them.
    set(_cyxwiz_dumpbin_arg "")
    if(MSVC AND CMAKE_LINKER)
        get_filename_component(_cyxwiz_linker_dir "${CMAKE_LINKER}" DIRECTORY)
        set(_cyxwiz_dumpbin_arg --dumpbin "${_cyxwiz_linker_dir}/dumpbin.exe")
    endif()
    add_test(NAME no_fftw_link_check
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_no_fftw.py"
                "$<TARGET_FILE:cyxwiz-backend>" "$<TARGET_FILE:cyxwiz-engine>" ${_cyxwiz_dumpbin_arg})
    set_tests_properties(no_fftw_link_check PROPERTIES SKIP_RETURN_CODE 77)
    # A C++ class the Engine and a plugin share does not change after a release
    # while a plugin built for that release still loads; the environments' C
    # header does not change at all. scripts/checks/plugin_headers.json has the
    # last release's.
    add_test(NAME plugin_headers_check
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_plugin_headers.py" "${CMAKE_SOURCE_DIR}")
    # docs/internals/test-index.md lists every test and whether ctest runs it,
    # read from the test sources and these CMake files; it fails when a test is
    # added, renamed, registered or re-described without regenerating the page.
    add_test(NAME test_index_docs
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/docs/generate_test_index.py" --check)
    # docs/sdk/cpp-api is the C++ API reference Doxygen reads from the plugin SDK
    # headers; it fails when a header's declarations or comments change without
    # regenerating the pages. Skipped where Doxygen (pinned 1.9.8) is missing.
    find_program(DOXYGEN_EXECUTABLE doxygen)
    set(_cyxwiz_doxygen_arg "")
    if(DOXYGEN_EXECUTABLE)
        set(_cyxwiz_doxygen_arg "--doxygen=${DOXYGEN_EXECUTABLE}")
    endif()
    add_test(NAME cpp_api_docs
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/docs/generate_cpp_api.py" --check
                ${_cyxwiz_doxygen_arg})
    set_tests_properties(cpp_api_docs PROPERTIES SKIP_RETURN_CODE 77)
endif()

# ===== Test: the missing-values fix card and its steps (TOFIX223 0.3) =====
add_executable(test_missing_values_presentation
    tests/test_missing_values_presentation.cpp
)
target_link_libraries(test_missing_values_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_missing_values_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_missing_values_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_missing_values_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME missing_values_presentation COMMAND test_missing_values_presentation)

# ===== Test: the Row Filter's condition as dialog rows (TOFIX129 B-5) =====
add_executable(test_filter_condition
    tests/test_filter_condition.cpp
)
target_link_libraries(test_filter_condition PRIVATE cyxwiz-engine-lib)
target_include_directories(test_filter_condition PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_filter_condition PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_filter_condition PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME filter_condition COMMAND test_filter_condition)

add_executable(test_compile_report_presentation
    tests/test_compile_report_presentation.cpp
)
target_link_libraries(test_compile_report_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_compile_report_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_compile_report_presentation PRIVATE
    cyxwiz-training-core
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_compile_report_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_compile_report_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME compile_report_presentation COMMAND test_compile_report_presentation)

# The Studio canvas bar's words and folding (TOFIX178 UI-1).
add_executable(test_studio_toolbar_presentation
    tests/test_studio_toolbar_presentation.cpp
)
target_link_libraries(test_studio_toolbar_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_studio_toolbar_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_studio_toolbar_presentation PRIVATE cyxwiz-training-core nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_studio_toolbar_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_studio_toolbar_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME studio_toolbar_presentation COMMAND test_studio_toolbar_presentation)

# The canvas graph's unsaved mark: a run's data load is not an edit.
add_executable(test_saved_graph_unsaved
    tests/test_saved_graph_unsaved.cpp
)
target_link_libraries(test_saved_graph_unsaved PRIVATE cyxwiz-engine-lib)
target_include_directories(test_saved_graph_unsaved PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_saved_graph_unsaved PRIVATE cyxwiz-training-core nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_saved_graph_unsaved PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_saved_graph_unsaved PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME saved_graph_unsaved COMMAND test_saved_graph_unsaved)

# The node canvas during a training run: the wires' motion, tags, readout and cycle.
add_executable(test_training_flow_presentation
    tests/test_training_flow_presentation.cpp
)
target_link_libraries(test_training_flow_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_training_flow_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_training_flow_presentation PRIVATE
    cyxwiz-training-core
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_training_flow_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_training_flow_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME training_flow_presentation COMMAND test_training_flow_presentation)

# ===== Test: Test Results wording and exports (TOFIX129 B5) =====
add_executable(test_test_results_presentation
    tests/test_test_results_presentation.cpp
)
target_link_libraries(test_test_results_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_test_results_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_test_results_presentation PRIVATE
    cyxwiz-training-core
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_test_results_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
target_compile_definitions(test_test_results_presentation PRIVATE
    CYXWIZ_EVALUATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/evaluation_sklearn.json"
    CYXWIZ_CLASSIFICATION_METRICS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/classification_metrics_sklearn_pytorch.json")
set_target_properties(test_test_results_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_results_presentation COMMAND test_test_results_presentation)

set_target_properties(test_saved_ner_sequence_smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Results > Test threshold and calibration vs scikit-learn (TOFIX129 D11) =====
add_executable(test_threshold_calibration
    tests/test_threshold_calibration.cpp
)
target_link_libraries(test_threshold_calibration PRIVATE cyxwiz-engine-lib)
target_include_directories(test_threshold_calibration PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_threshold_calibration PRIVATE cyxwiz-training-core nlohmann_json::nlohmann_json cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_threshold_calibration PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
target_compile_definitions(test_threshold_calibration PRIVATE
    CYXWIZ_EVALUATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/evaluation_sklearn.json"
    CYXWIZ_THRESHOLD_CALIBRATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/threshold_calibration_sklearn.json")
set_target_properties(test_threshold_calibration PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME threshold_calibration_sklearn_parity COMMAND test_threshold_calibration)

# ===== Test: Training Batcher Setup Helper =====
add_executable(test_training_batcher_setup
    tests/test_training_batcher_setup.cpp
)
target_link_libraries(test_training_batcher_setup PRIVATE cyxwiz-training-core)

target_include_directories(test_training_batcher_setup PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_training_batcher_setup PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

add_custom_target(copy_test_training_batcher_setup_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_training_batcher_setup>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_TRAINING_CORE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_training_batcher_setup>/computation_truth_fixtures/training_core_pytorch.json"
    SOURCES "${CYXWIZ_TRAINING_CORE_PYTORCH_FIXTURE}"
    VERBATIM
)

add_dependencies(test_training_batcher_setup
    copy_test_training_batcher_setup_fixture
)

if(WIN32)
    target_compile_definitions(test_training_batcher_setup PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_training_batcher_setup PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Tests: DataConvert service, workbook adapter and disk reload =====
foreach(data_convert_test IN ITEMS
        test_data_convert_service test_excel_table_adapter test_data_convert_reload)
    add_executable(${data_convert_test}
        tests/${data_convert_test}.cpp
        src/core/data_convert_service.cpp
        src/core/arrow_dataset.cpp
    )
    target_include_directories(${data_convert_test} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
    )
    target_link_libraries(${data_convert_test} PRIVATE
        Arrow::arrow_shared
        Parquet::parquet_shared
        spdlog::spdlog
        fmt::fmt
        nlohmann_json::nlohmann_json
    )
    if(HighFive_FOUND)
        target_link_libraries(${data_convert_test} PRIVATE HighFive)
        target_compile_definitions(${data_convert_test} PRIVATE CYXWIZ_HAS_HDF5)
    endif()
    if(WIN32)
        target_compile_definitions(${data_convert_test} PRIVATE
            _CRT_SECURE_NO_WARNINGS
            NOMINMAX
        )
    endif()
    set_target_properties(${data_convert_test} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endforeach()

target_sources(test_excel_table_adapter PRIVATE tests/test_xlsx_archive_guard.cpp)

# The same adapter contract is exercised with and without the optional reader.
foreach(hdf5_test IN ITEMS test_hdf5_table_adapter test_hdf5_table_adapter_unavailable
                          test_hdf5_browser_page test_hdf5_browser_page_unavailable)
    add_executable(${hdf5_test} src/core/hdf5_table_adapter.cpp)
    if(hdf5_test MATCHES "^test_hdf5_browser_page")
        target_sources(${hdf5_test} PRIVATE tests/test_hdf5_browser_page.cpp src/utils/hdf5_browser_page.cpp)
    else()
        target_sources(${hdf5_test} PRIVATE tests/test_hdf5_table_adapter.cpp)
    endif()
    target_include_directories(${hdf5_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(${hdf5_test} PRIVATE Arrow::arrow_shared)
    if(WIN32)
        target_compile_definitions(${hdf5_test} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    endif()
    set_target_properties(${hdf5_test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endforeach()
if(HighFive_FOUND)
    foreach(hdf5_test IN ITEMS test_hdf5_table_adapter test_hdf5_browser_page)
        target_link_libraries(${hdf5_test} PRIVATE HighFive)
        target_compile_definitions(${hdf5_test} PRIVATE CYXWIZ_HAS_HDF5)
    endforeach()
endif()

add_executable(test_data_convert_task
    tests/test_data_convert_task.cpp
)
target_link_libraries(test_data_convert_task PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_convert_task PRIVATE cyxwiz-training-core)
target_include_directories(test_data_convert_task PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_data_convert_task PRIVATE
    cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared
    spdlog::spdlog nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_data_convert_task PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_data_convert_task PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_hdf5_input_settings
    tests/test_hdf5_input_settings.cpp)
target_link_libraries(test_hdf5_input_settings PRIVATE cyxwiz-engine-lib)
target_include_directories(test_hdf5_input_settings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_hdf5_input_settings PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

foreach(hdf5_inspection_test IN ITEMS test_hdf5_inspection_task test_hdf5_inspection_task_unavailable
                                     test_hdf5_source_inspector test_hdf5_source_load_task
                                     test_hdf5_source_load_task_unavailable)
    add_executable(${hdf5_inspection_test}
        src/core/hdf5_source_identity.cpp
        src/core/hdf5_input_settings.cpp
        src/core/hdf5_table_adapter.cpp
        src/core/async_task_manager.cpp
        src/core/runtime_log_run_context.cpp
        src/core/training_trace_collector.cpp
        src/core/crash_run_recorder.cpp)
    if(hdf5_inspection_test MATCHES "^test_hdf5_source_load_task")
        target_sources(${hdf5_inspection_test} PRIVATE
            src/core/hdf5_source_load_task.cpp tests/test_hdf5_source_load_task.cpp)
    else()
        target_sources(${hdf5_inspection_test} PRIVATE
            src/core/hdf5_inspection_task.cpp src/utils/hdf5_browser_page.cpp)
    endif()
    if(hdf5_inspection_test STREQUAL "test_hdf5_source_inspector")
        target_sources(${hdf5_inspection_test} PRIVATE
            tests/test_hdf5_source_inspector.cpp
            src/gui/hdf5_source_inspector.cpp
            src/gui/hdf5_source_inspector_render.cpp
            src/gui/data_preview_table_renderer.cpp
            src/gui/ui_buttons.cpp src/gui/ui_tokens.cpp src/core/appearance_options.cpp)
        target_link_libraries(${hdf5_inspection_test} PRIVATE imgui::imgui)
    elseif(hdf5_inspection_test MATCHES "^test_hdf5_inspection_task")
        target_sources(${hdf5_inspection_test} PRIVATE tests/test_hdf5_inspection_task.cpp)
    endif()
    target_include_directories(${hdf5_inspection_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(${hdf5_inspection_test} PRIVATE
        cyxwiz-backend Arrow::arrow_shared spdlog::spdlog nlohmann_json::nlohmann_json)
    if(HighFive_FOUND AND NOT hdf5_inspection_test MATCHES "_unavailable$")
        target_link_libraries(${hdf5_inspection_test} PRIVATE HighFive)
        target_compile_definitions(${hdf5_inspection_test} PRIVATE CYXWIZ_HAS_HDF5)
        if(hdf5_inspection_test STREQUAL "test_hdf5_source_load_task")
            target_sources(${hdf5_inspection_test} PRIVATE
                src/core/arrow_dataset.cpp src/core/dataset_audit.cpp
                src/core/image_utils.cpp src/core/parquet_backed_dataset.cpp src/core/cache_prune.cpp)
            target_link_libraries(${hdf5_inspection_test} PRIVATE
                Parquet::parquet_shared ${OpenCV_LIBS})
        endif()
    endif()
    if(WIN32)
        target_compile_definitions(${hdf5_inspection_test} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    endif()
    set_target_properties(${hdf5_inspection_test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endforeach()

add_executable(test_data_convert_format_controls tests/test_data_convert_format_controls.cpp)
target_link_libraries(test_data_convert_format_controls PRIVATE imgui::imgui)
set_target_properties(test_data_convert_format_controls PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Shared bounded data preview service =====
# ===== Test: Windows of their own (TOFIX129 A8) =====
add_executable(test_separate_windows
    tests/test_separate_windows.cpp
)
target_link_libraries(test_separate_windows PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_separate_windows PRIVATE imgui::imgui spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_separate_windows PRIVATE NOMINMAX)
endif()
set_target_properties(test_separate_windows PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME separate_windows_contract COMMAND test_separate_windows)

if(WIN32)
    add_executable(test_glfw_activation tests/test_glfw_activation.cpp)
    target_link_libraries(test_glfw_activation PRIVATE glfw user32)
    set_target_properties(test_glfw_activation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME glfw_activation_contract COMMAND test_glfw_activation)
endif()

add_executable(test_data_preview_controls
    tests/test_data_preview_controls.cpp
)
target_link_libraries(test_data_preview_controls PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_preview_controls PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_data_preview_controls PRIVATE imgui::imgui)
if(WIN32)
    target_compile_definitions(test_data_preview_controls PRIVATE NOMINMAX)
endif()
set_target_properties(test_data_preview_controls PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(test_data_preview_service
    tests/test_data_preview_service.cpp
)
target_link_libraries(test_data_preview_service PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_preview_service PRIVATE cyxwiz-training-core)

target_include_directories(test_data_preview_service PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
    ${CMAKE_BINARY_DIR}/cyxwiz-backend/include
)

target_link_libraries(test_data_preview_service PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
)

if(HighFive_FOUND)
    target_link_libraries(test_data_preview_service PRIVATE HighFive)
    target_compile_definitions(test_data_preview_service PRIVATE CYXWIZ_HAS_HDF5)
endif()

if(WIN32)
    target_compile_definitions(test_data_preview_service PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_data_preview_service PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(test_hdf5_prepared_source
    tests/test_hdf5_prepared_source.cpp
    tests/test_hdf5_apply_preparation.cpp)
target_link_libraries(test_hdf5_prepared_source PRIVATE cyxwiz-engine-lib)
target_include_directories(test_hdf5_prepared_source PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_hdf5_prepared_source PRIVATE
    cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared ${OpenCV_LIBS}
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(HighFive_FOUND)
    target_link_libraries(test_hdf5_prepared_source PRIVATE HighFive)
    target_compile_definitions(test_hdf5_prepared_source PRIVATE CYXWIZ_HAS_HDF5)
endif()
if(WIN32)
    target_compile_definitions(test_hdf5_prepared_source PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_hdf5_prepared_source PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_hdf5_loaded_source_verifier
    tests/test_hdf5_loaded_source_verifier.cpp)
target_link_libraries(test_hdf5_loaded_source_verifier PRIVATE cyxwiz-engine-lib)
target_include_directories(test_hdf5_loaded_source_verifier PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_hdf5_loaded_source_verifier PRIVATE
    cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_hdf5_loaded_source_verifier PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_hdf5_loaded_source_verifier PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_tabular_publication
    tests/test_tabular_publication.cpp
    tests/test_tabular_publication_staged.cpp)
target_link_libraries(test_tabular_publication PRIVATE cyxwiz-engine-lib)
target_include_directories(test_tabular_publication PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_tabular_publication PRIVATE
    cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_tabular_publication PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_tabular_publication PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Stable error-code catalog and formatting =====
add_executable(test_error_codes
    tests/test_error_codes.cpp
)

target_include_directories(test_error_codes PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)

if(WIN32)
    target_compile_definitions(test_error_codes PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_error_codes PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Bounded runtime log store and spdlog ingestion =====
add_executable(test_runtime_log_store
    tests/test_runtime_log_store.cpp
)
target_link_libraries(test_runtime_log_store PRIVATE cyxwiz-training-core)

target_include_directories(test_runtime_log_store PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_runtime_log_store PRIVATE
    spdlog::spdlog
)

if(WIN32)
    target_compile_definitions(test_runtime_log_store PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_runtime_log_store PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Runtime log filter grammar, evaluation, and bounded query =====
add_executable(test_runtime_log_filter
    tests/test_runtime_log_filter.cpp
)
target_link_libraries(test_runtime_log_filter PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_runtime_log_filter PRIVATE cyxwiz-training-core)

target_include_directories(test_runtime_log_filter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(WIN32)
    target_compile_definitions(test_runtime_log_filter PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_runtime_log_filter PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Runtime log inspector criteria, facets, and frozen views =====
add_executable(test_runtime_log_inspector
    tests/test_runtime_log_inspector.cpp
)
target_link_libraries(test_runtime_log_inspector PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_runtime_log_inspector PRIVATE cyxwiz-training-core)

target_include_directories(test_runtime_log_inspector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(WIN32)
    target_compile_definitions(test_runtime_log_inspector PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_runtime_log_inspector PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Benchmark: Runtime-log append/query cost and structural bounds =====
add_executable(benchmark_runtime_log_observability
    tests/benchmark_runtime_log_observability.cpp
)
target_link_libraries(benchmark_runtime_log_observability PRIVATE cyxwiz-engine-lib)
target_link_libraries(benchmark_runtime_log_observability PRIVATE cyxwiz-training-core)

target_include_directories(benchmark_runtime_log_observability PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(WIN32)
    target_compile_definitions(benchmark_runtime_log_observability PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(benchmark_runtime_log_observability PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Frozen runtime-log export, redaction, and serialization =====
add_executable(test_runtime_log_export
    tests/test_runtime_log_export.cpp
)
target_link_libraries(test_runtime_log_export PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_runtime_log_export PRIVATE cyxwiz-training-core)

target_include_directories(test_runtime_log_export PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_runtime_log_export PRIVATE
    nlohmann_json::nlohmann_json
)

if(WIN32)
    target_compile_definitions(test_runtime_log_export PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_runtime_log_export PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Runtime observability settings persistence =====
add_executable(test_engine_config_observability
    tests/test_engine_config_observability.cpp
)
target_link_libraries(test_engine_config_observability PRIVATE cyxwiz-engine-lib)

target_include_directories(test_engine_config_observability PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_engine_config_observability PRIVATE
    cyxwiz-protocol
    nlohmann_json::nlohmann_json
    spdlog::spdlog
)

if(WIN32)
    target_compile_definitions(test_engine_config_observability PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_engine_config_observability PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: where the Engine writes (user folders, run files) =====
add_executable(test_user_folders
    tests/test_user_folders.cpp
)
target_link_libraries(test_user_folders PRIVATE cyxwiz-engine-lib)
target_include_directories(test_user_folders PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_user_folders PRIVATE cyxwiz-runtime-bootstrap)
if(WIN32)
    target_compile_definitions(test_user_folders PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_user_folders PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_user_folders COMMAND test_user_folders)

# ===== Test: the add-on catalog the Engine passes to the Installer =====
add_executable(test_installer_catalog_arguments
    tests/test_installer_catalog_arguments.cpp
    src/core/installer_catalog_arguments.cpp
)
set_target_properties(test_installer_catalog_arguments PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_installer_catalog_arguments COMMAND test_installer_catalog_arguments)

# ===== Test: each running Engine's own log; only the first writes the layout =====
add_executable(test_engine_instance
    tests/test_engine_instance.cpp
    src/core/engine_instance.cpp
    src/core/exclusive_file.cpp
)
set_target_properties(test_engine_instance PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_engine_instance COMMAND test_engine_instance)

# ===== Test: one settings folder on Linux and macOS, a one-time move =====
add_executable(test_settings_folder_move
    tests/test_settings_folder_move.cpp
    src/core/settings_folder_move.cpp
)
target_include_directories(test_settings_folder_move PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_settings_folder_move PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_settings_folder_move PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_settings_folder_move COMMAND test_settings_folder_move)

# ===== Test: Runtime Console command registry and bounded log commands =====
add_executable(test_runtime_console_commands
    tests/test_runtime_console_commands.cpp
)
target_link_libraries(test_runtime_console_commands PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_runtime_console_commands PRIVATE cyxwiz-training-core)

target_include_directories(test_runtime_console_commands PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)

target_link_libraries(test_runtime_console_commands PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_runtime_console_commands PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_runtime_console_commands PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Console session model =====
add_executable(test_console_session_model
    tests/test_console_session_model.cpp
)
target_link_libraries(test_console_session_model PRIVATE cyxwiz-engine-lib)

target_include_directories(test_console_session_model PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_console_session_model PRIVATE
    imgui::imgui
    libvterm::vterm
)

if(UNIX AND NOT APPLE)
    target_link_libraries(test_console_session_model PRIVATE util)
endif()

if(WIN32)
    target_compile_definitions(test_console_session_model PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
    # ConPTY attachment differs for console-subsystem parents. CyxWiz is a GUI
    # application, so exercise the shell backend under the same host topology.
    set_target_properties(test_console_session_model PROPERTIES
        WIN32_EXECUTABLE TRUE
    )
    target_link_options(test_console_session_model PRIVATE
        /ENTRY:mainCRTStartup
    )
endif()

set_target_properties(test_console_session_model PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# cyxwiz-training-core comes from cmake/CyxWizTrainingCore.cmake (included above).
target_link_libraries(cyxwiz-engine-objects PUBLIC cyxwiz-training-core)
cyxwiz_enable_pch(cyxwiz-engine-objects)


function(configure_training_executor_harness target_name)
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(${target_name} PRIVATE
        cyxwiz-training-core
        Arrow::arrow_shared
        Parquet::parquet_shared
        spdlog::spdlog
        fmt::fmt
        nlohmann_json::nlohmann_json
        cyxwiz-backend
    )

    if(WIN32)
        target_compile_definitions(${target_name} PRIVATE
            _CRT_SECURE_NO_WARNINGS
            NOMINMAX
        )
    endif()

    set_target_properties(${target_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endfunction()

# ===== Test: shipped patterns insert, compile and train (TOFIX178 4b) =====
add_executable(test_shipped_patterns
    tests/test_shipped_patterns.cpp
)
target_link_libraries(test_shipped_patterns PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_shipped_patterns)
target_link_libraries(test_shipped_patterns PRIVATE OpenSSL::Crypto imgui::imgui)
add_test(NAME shipped_patterns COMMAND test_shipped_patterns)

# Regression: checkpoint weights retain their owner across testing workers.
add_executable(test_testing_device_handoff
    tests/test_testing_device_handoff.cpp)
target_link_libraries(test_testing_device_handoff PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_testing_device_handoff)
# Results > Cross-validation / Learning curve wording (TOFIX129 D4)
add_executable(test_cross_validation_presentation
    tests/test_cross_validation_presentation.cpp)
target_link_libraries(test_cross_validation_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_cross_validation_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_cross_validation_presentation PRIVATE cyxwiz-training-core spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json cyxwiz-backend)
set_target_properties(test_cross_validation_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME cross_validation_presentation COMMAND test_cross_validation_presentation)

# Cross-validation refits the data steps before the Data Split in each fold (TOFIX272 272.1)
add_executable(test_cross_validation_refit
    tests/test_cross_validation_refit.cpp)
target_link_libraries(test_cross_validation_refit PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_cross_validation_refit)

# The cross-validation fold plan and the pipeline run's fold marks (TOFIX272 272.1)
add_executable(test_cross_validation_folds
    tests/test_cross_validation_folds.cpp)
target_link_libraries(test_cross_validation_folds PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_cross_validation_folds)

# Cross-validation of a time-to-event graph: C-index per fold (TOFIX272 272.2)
add_executable(test_cross_validation_time_to_event
    tests/test_cross_validation_time_to_event.cpp)
target_link_libraries(test_cross_validation_time_to_event PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_cross_validation_time_to_event)

# Cross-validation of a graph that trains nothing, its Data Split fed through
# a Cox Model: the Cox Model fitted per fold, against lifelines (TOFIX272 272.3)
add_executable(test_cross_validation_cox_model
    tests/test_cross_validation_cox_model.cpp)
target_link_libraries(test_cross_validation_cox_model PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_cross_validation_cox_model)
target_compile_definitions(test_cross_validation_cox_model PRIVATE
    CYXWIZ_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples"
    CYXWIZ_CROSS_VALIDATION_COX_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_validation_cox_model.json"
    CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_validation_time_to_event.json")

# Cross-validation of graphs that fit model steps (risks, numbers, classes, a
# blend), against lifelines, xgboost and scikit-learn (TOFIX274 274.2c, 274.4b)
add_executable(test_cross_validation_model_steps
    tests/test_cross_validation_model_steps.cpp)
target_link_libraries(test_cross_validation_model_steps PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_cross_validation_model_steps)
target_compile_definitions(test_cross_validation_model_steps PRIVATE
    CYXWIZ_CROSS_VALIDATION_MODEL_STEPS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_validation_model_steps.json")

# A run of a graph's data steps handed back: each step's query run again gives
# its table, and its files stay in the run's folder (TOFIX188 188.1a)
add_executable(test_step_run_capture
    tests/test_step_run_capture.cpp)
target_link_libraries(test_step_run_capture PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_step_run_capture)
add_test(NAME step_run_capture COMMAND test_step_run_capture)

# A table graph written out as a package: what is refused, the files, and the
# cases tests/table_package/check_table_package.py scores with the package's own
# programs (TOFIX188 188.1a)
add_executable(test_table_package
    tests/test_table_package.cpp)
target_link_libraries(test_table_package PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_table_package)
target_compile_definitions(test_table_package PRIVATE
    CYXWIZ_TABLE_PACKAGE_CASES="${CMAKE_BINARY_DIR}/oracle/table_package")
# The programs it copies stand beside the test, as they stand beside the Engine
add_dependencies(test_table_package cyxwiz-python-tools)

# Train on all rows after a cross-validation: the pool trains, the test rows
# stay for Test; a Cox Model graph's one fit against lifelines (TOFIX272 272.4)
add_executable(test_cross_validation_all_rows
    tests/test_cross_validation_all_rows.cpp)
target_link_libraries(test_cross_validation_all_rows PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_cross_validation_all_rows)
target_compile_definitions(test_cross_validation_all_rows PRIVATE
    CYXWIZ_CROSS_VALIDATION_COX_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_validation_cox_model.json"
    CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_validation_time_to_event.json")

# Cross-validation and learning curves that train the graph, against PyTorch (TOFIX129 D4)
add_executable(test_computation_truth_cross_validation
    tests/computation_truth/test_computation_truth_cross_validation.cpp)
target_link_libraries(test_computation_truth_cross_validation PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_computation_truth_cross_validation)
target_compile_definitions(test_computation_truth_cross_validation PRIVATE
    CYXWIZ_CROSS_VALIDATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_validation_pytorch.json"
    CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_validation_time_to_event.json")

# ===== Test: TrainingExecutor Arrow/Parquet Parity =====
add_executable(test_causal_lm_testing
    tests/test_causal_lm_testing.cpp)
target_link_libraries(test_causal_lm_testing PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_causal_lm_testing)

# Warm start from a checkpoint (TOFIX143 P2)
add_executable(test_warm_start_checkpoint
    tests/test_warm_start_checkpoint.cpp)
configure_training_executor_harness(test_warm_start_checkpoint)
add_test(NAME WarmStartCheckpoint COMMAND test_warm_start_checkpoint)

# ===== Test: checkpoint v2, one format for best and resume (TOFIX242 2.6) =====
# An oracle test (the restored best against PyTorch's load_state_dict).
set(CYXWIZ_BEST_RESTORE_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/best_restore_pytorch.json")
add_executable(test_training_checkpoint
    tests/test_training_checkpoint.cpp)
configure_training_executor_harness(test_training_checkpoint)
target_compile_definitions(test_training_checkpoint PRIVATE
    CYXWIZ_BEST_RESTORE_FIXTURE="${CYXWIZ_BEST_RESTORE_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_training_checkpoint_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_training_checkpoint>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_BEST_RESTORE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_training_checkpoint>/computation_truth_fixtures/best_restore_pytorch.json"
    SOURCES "${CYXWIZ_BEST_RESTORE_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_training_checkpoint copy_test_training_checkpoint_fixture)

# ===== Test: how a run ends (Stop after steps and minutes, the epochs, early stopping), a resume past it, and the
# largest batch that fits, on a real run (TOFIX222) =====
add_executable(test_run_ends tests/test_run_ends.cpp)
configure_training_executor_harness(test_run_ends)

# ===== Test: the rules of a run's end, its clock, and what its record says of the wait and of a try (TOFIX222) =====
add_executable(test_run_limit tests/test_run_limit.cpp)
configure_training_executor_harness(test_run_limit)
add_test(NAME run_limit COMMAND test_run_limit)

# ===== Test: the search for the largest batch that fits, with a step made up by the test (TOFIX222) =====
add_executable(test_largest_batch tests/test_largest_batch.cpp)
configure_training_executor_harness(test_largest_batch)
add_test(NAME largest_batch COMMAND test_largest_batch)

# ===== Test: the tokenizer kept in every checkpoint (TOFIX159) =====
add_executable(test_checkpoint_tokenizer
    tests/test_checkpoint_tokenizer.cpp)
configure_training_executor_harness(test_checkpoint_tokenizer)
add_test(NAME CheckpointTokenizer COMMAND test_checkpoint_tokenizer)

# ===== Test: Preference tuning step (DPO, next to test_sequence_logprob's math) =====
add_executable(test_language_graph tests/test_language_graph.cpp)
target_link_libraries(test_language_graph PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_language_graph)
add_test(NAME LanguageGraph COMMAND test_language_graph)

add_executable(test_language_ppo tests/test_language_ppo.cpp)
target_link_libraries(test_language_ppo PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_language_ppo)
add_test(NAME LanguagePPO COMMAND test_language_ppo)

add_executable(test_grpo tests/test_grpo.cpp)
target_link_libraries(test_grpo PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_grpo)
add_test(NAME LanguageGRPO COMMAND test_grpo)

add_executable(test_language_rollout tests/test_language_rollout.cpp)
target_link_libraries(test_language_rollout PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_language_rollout)
add_test(NAME LanguageRollout COMMAND test_language_rollout)

add_executable(test_human_feedback tests/test_human_feedback.cpp)
target_link_libraries(test_human_feedback PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_human_feedback)
add_test(NAME HumanFeedback COMMAND test_human_feedback)

add_executable(test_preference_presentation tests/test_preference_presentation.cpp src/core/preference_presentation.cpp)
target_include_directories(test_preference_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(test_preference_presentation PRIVATE cxx_std_17)
add_test(NAME PreferencePresentation COMMAND test_preference_presentation)

add_executable(test_preference_step tests/test_preference_step.cpp)
configure_training_executor_harness(test_preference_step)
add_test(NAME PreferenceStep COMMAND test_preference_step)

# Optional external weights and human-ranked pairs. See tests/prepare_preference_decoder.py.
add_executable(test_preference_decoder EXCLUDE_FROM_ALL tests/test_preference_decoder.cpp)
configure_training_executor_harness(test_preference_decoder)

add_executable(test_preference_graph EXCLUDE_FROM_ALL tests/test_preference_graph.cpp)
configure_training_executor_harness(test_preference_graph)
target_link_libraries(test_preference_graph PRIVATE cyxwiz-build-info)
if(TARGET cyxwiz-route-probe)
    target_sources(test_preference_graph PRIVATE src/core/route_qualification_service.cpp)
    target_link_libraries(test_preference_graph PRIVATE cyxwiz-runtime-bootstrap)
    target_compile_definitions(test_preference_graph PRIVATE
        CYXWIZ_PREFERENCE_ROUTE_PROBE="$<TARGET_FILE:cyxwiz-route-probe>")
    add_dependencies(test_preference_graph cyxwiz-route-probe)
endif()

# ===== Test: sequence batches padded to their longest row =====
add_executable(test_sequence_batch_padding tests/test_sequence_batch_padding.cpp)
configure_training_executor_harness(test_sequence_batch_padding)
add_test(NAME SequenceBatchPadding COMMAND test_sequence_batch_padding)

add_executable(test_training_executor_arrow_parquet
    tests/test_training_executor_arrow_parquet.cpp
)
target_link_libraries(test_training_executor_arrow_parquet PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_training_executor_arrow_parquet)
add_executable(test_studio_update_capture tests/test_studio_update_capture.cpp)
configure_training_executor_harness(test_studio_update_capture)
add_test(NAME studio_rolling_training COMMAND test_studio_update_capture --rolling)
add_executable(test_studio_rolling_capture tests/test_studio_rolling_capture.cpp)
configure_training_executor_harness(test_studio_rolling_capture)
add_test(NAME studio_rolling_capture COMMAND test_studio_rolling_capture)
add_executable(test_update_history tests/test_update_history.cpp)
configure_training_executor_harness(test_update_history)
add_test(NAME studio_update_history COMMAND test_update_history)
target_sources(test_training_executor_arrow_parquet PRIVATE tests/test_training_randomness.cpp)
target_sources(test_training_executor_arrow_parquet PRIVATE
    tests/test_training_spatial_ingress.cpp)

# Feature Importance feeds the model as Run Test does (TOFIX145 G48): the
# permutation baseline equals the test's accuracy on the same rows.
add_executable(test_feature_importance_inputs tests/test_feature_importance_inputs.cpp)
target_link_libraries(test_feature_importance_inputs PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_feature_importance_inputs)
add_test(NAME feature_importance_inputs COMMAND test_feature_importance_inputs)

# Normalize from the training rows kept with the checkpoint (TOFIX253 Part B):
# a resume, a warm start and a checkpoint loaded for testing take its values.
add_executable(test_normalize_from_checkpoint tests/test_normalize_from_checkpoint.cpp)
target_link_libraries(test_normalize_from_checkpoint PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
configure_training_executor_harness(test_normalize_from_checkpoint)
# An oracle test (CYXWIZ_ORACLE_TESTS): Each column against PyTorch's
# per-feature standardisation (normalize_columns_pytorch.json).

# The decision boundary of a network trained in the Engine (TOFIX134 S2).
add_executable(test_neural_boundary_source tests/test_neural_boundary_source.cpp)
target_link_libraries(test_neural_boundary_source PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_neural_boundary_source)
target_compile_definitions(test_neural_boundary_source PRIVATE CYXWIZ_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples")
add_test(NAME neural_boundary_source COMMAND test_neural_boundary_source)

# ===== Test: Sparse first-projection TrainingExecutor lifecycle =====
add_executable(test_sparse_training_executor
    tests/test_sparse_training_executor.cpp
)
configure_training_executor_harness(test_sparse_training_executor)

# ===== Test: one executor constructor for every kind of data =====
# Tables in memory and on disk, resolved roles, sparse sets, token windows,
# prebuilt and host-built role batchers train through TrainingExecutor's one
# constructor with the losses they had before it (TOFIX242 2.3f).
add_executable(test_training_executor_one_entry
    tests/test_training_executor_one_entry.cpp
)
configure_training_executor_harness(test_training_executor_one_entry)

# Training loop benchmark (TOFIX178 0.6): an epoch of TrainingExecutor on TF-IDF-shaped sparse rows.
add_executable(cyxwiz-bench-training-loop tests/tool_bench_training_loop.cpp)
configure_training_executor_harness(cyxwiz-bench-training-loop)

# ===== Test: cooperative lifecycle on host-built batchers =====
# Training no longer reads DatasetHandle datasets (TOFIX242 2.3d); the test
# builds its own batchers over one (the DatasetBatcher went with 2.3e).
add_executable(test_training_executor_dataset_handle
    tests/test_training_executor_dataset_handle.cpp
)
configure_training_executor_harness(test_training_executor_dataset_handle)

add_custom_target(copy_test_training_executor_arrow_parquet_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_training_executor_arrow_parquet>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_TRAINING_CORE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_training_executor_arrow_parquet>/computation_truth_fixtures/training_core_pytorch.json"
    SOURCES "${CYXWIZ_TRAINING_CORE_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_training_executor_arrow_parquet
    copy_test_training_executor_arrow_parquet_fixture
)

# ===== Test: Training scheduler cadence/state/checkpoint lifecycle =====
add_executable(test_training_scheduler_lifecycle
    tests/test_training_scheduler_lifecycle.cpp
)
configure_training_executor_harness(test_training_scheduler_lifecycle)

# ===== Test: TrainingManager Session Orchestration =====
add_executable(test_training_manager_session
    tests/test_training_manager_session.cpp
)
target_link_libraries(test_training_manager_session PRIVATE cyxwiz-engine-lib SndFile::sndfile)
configure_training_executor_harness(test_training_manager_session)
target_link_libraries(test_training_manager_session PRIVATE
    cyxwiz-implot3d
    imgui::imgui
    implot::implot
)

# ===== Benchmark: Ticket 85 APS-style dense training =====
add_executable(test_dense_training_benchmark
    tests/benchmarks/test_dense_training_benchmark.cpp
)
configure_training_executor_harness(test_dense_training_benchmark)
if(WIN32)
    target_link_libraries(test_dense_training_benchmark PRIVATE Psapi)
endif()

# ===== Test: Graph Topology Utilities =====
add_executable(test_graph_topology_utils
    tests/test_graph_topology_utils.cpp
)
target_link_libraries(test_graph_topology_utils PRIVATE cyxwiz-training-core)

target_include_directories(test_graph_topology_utils PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_graph_topology_utils PRIVATE
    imgui::imgui
)

if(WIN32)
    target_compile_definitions(test_graph_topology_utils PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_graph_topology_utils PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Text Arrow Adapter =====
add_executable(test_text_arrow_adapter
    tests/test_text_arrow_adapter.cpp
)
target_link_libraries(test_text_arrow_adapter PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_text_arrow_adapter PRIVATE cyxwiz-training-core)

target_include_directories(test_text_arrow_adapter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_arrow_adapter PRIVATE
    Arrow::arrow_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_text_arrow_adapter PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_arrow_adapter PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Image/Audio Train-only drop_last =====
add_executable(test_modality_batcher_drop_last
    tests/test_modality_batcher_drop_last.cpp
)
target_link_libraries(test_modality_batcher_drop_last PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_modality_batcher_drop_last PRIVATE cyxwiz-image-cv)
target_link_libraries(test_modality_batcher_drop_last PRIVATE cyxwiz-training-core)

target_include_directories(test_modality_batcher_drop_last PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_modality_batcher_drop_last PRIVATE
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_modality_batcher_drop_last PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_modality_batcher_drop_last PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: an audio Validation / Test dataset wired to the Data Split, as training and Run Test read it =====
add_executable(test_audio_wired_roles
    tests/test_audio_wired_roles.cpp
)
target_link_libraries(test_audio_wired_roles PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_wired_roles PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui)
configure_training_executor_harness(test_audio_wired_roles)

# ===== Test: audio ingress: decoding against scipy, formats, names, the labels CSV, the waveform batch (TOFIX251 251.3) =====
# Writes its own FLAC, Ogg, Opus, AIFF and MP3 files with libsndfile.
find_package(SndFile CONFIG REQUIRED)
add_executable(test_audio_ingress
    tests/test_audio_ingress.cpp
)
target_link_libraries(test_audio_ingress PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_ingress PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_ingress)

# ===== Test: the audio manifest: unusable recordings, changed files, one class order, the kept check (TOFIX251 251.4) =====
add_executable(test_audio_manifest
    tests/test_audio_manifest.cpp
)
target_link_libraries(test_audio_manifest PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_manifest PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_manifest)

# ===== Test: the index of an audio dataset: what is found in its recordings, what is kept, what Samples shows =====
add_executable(test_sound_index
    tests/test_sound_index.cpp
)
target_link_libraries(test_sound_index PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sound_index PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_sound_index)

# ===== Test: the profile of an audio dataset, its features' statistics and its prepared sets =====
add_executable(test_sound_profile
    tests/test_sound_profile.cpp
)
target_link_libraries(test_sound_profile PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sound_profile PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_sound_profile)

# ===== Test: the parts of the split and what the model hears, as Samples shows them =====
add_executable(test_samples_of_a_graph
    tests/test_samples_of_a_graph.cpp
)
target_link_libraries(test_samples_of_a_graph PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_samples_of_a_graph PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_samples_of_a_graph)

# ===== Test: the texts of recordings read by character and the numbers counted for them, against Python (TOFIX251 251.11) =====
add_executable(test_paired_speech_source
    tests/test_paired_speech_source.cpp
)
target_link_libraries(test_paired_speech_source PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_paired_speech_source PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_paired_speech_source)

# ===== Test: the Data Loader's settings for every type of data: absent is off, refusals by name, conflicts, declared once (TOFIX222) =====
add_executable(test_loader_settings
    tests/test_loader_settings.cpp
)
target_link_libraries(test_loader_settings PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_loader_settings PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_loader_settings)

# ===== Test: the types of data: what a column is taken for (TOFIX222) =====
add_executable(test_data_types
    tests/test_data_types.cpp
)
target_link_libraries(test_data_types PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_types PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_data_types)

# ===== Test: the Dashboard's Samples widget: what a column's cells are, a page of rows, the files and their waves (TOFIX222) =====
add_executable(test_dashboard_samples
    tests/test_dashboard_samples.cpp
)
target_link_libraries(test_dashboard_samples PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_dashboard_samples PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_dashboard_samples)

# ===== Test: the pins of a Data Loader as data (TOFIX222) =====
add_executable(test_data_parts
    tests/test_data_parts.cpp
)
target_link_libraries(test_data_parts PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_parts PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_data_parts)

# ===== Test: the rows of a batch for one pin (TOFIX222) =====
add_executable(test_part_reader
    tests/test_part_reader.cpp
)
target_link_libraries(test_part_reader PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_part_reader PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_part_reader)

# ===== Test: a column that names picture files, read by a Picture pin: the batches of a set of pictures, bit for bit (TOFIX222) =====
add_executable(test_picture_reader
    tests/test_picture_reader.cpp
)
target_link_libraries(test_picture_reader PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_picture_reader PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_picture_reader)

# ===== Test: a column that names sound files, read by a Sound pin: the batches of a set of sounds, bit for bit; lists counted in a sound (TOFIX222) =====
add_executable(test_sound_reader
    tests/test_sound_reader.cpp
)
target_link_libraries(test_sound_reader PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sound_reader PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_sound_reader)

# ===== Test: what Apply finds in the cells of a table's columns, each type's own check, one of a type from outside (TOFIX222) =====
add_executable(test_column_check
    tests/test_column_check.cpp
)
target_link_libraries(test_column_check PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_column_check PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_column_check)

# ===== Test: the batches of a Data Loader's pins: a part a pin, the order of the rows, resume, refusals, a type from outside (TOFIX222) =====
add_executable(test_pins_batcher
    tests/test_pins_batcher.cpp
)
target_link_libraries(test_pins_batcher PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pins_batcher PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_pins_batcher)

# ===== Test: the pins of a Data Loader are what trains: compile, train, resume, test, show, export, refusals (TOFIX222) =====
add_executable(test_pins_training
    tests/test_pins_training.cpp
)
target_link_libraries(test_pins_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pins_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_pins_training)

# ===== Test: pictures a table names, in a graph: steps of a pin, compile, train, resume, test, refusals (TOFIX222) =====
add_executable(test_picture_pins
    tests/test_picture_pins.cpp
)
target_link_libraries(test_picture_pins PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_picture_pins PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_picture_pins)

# ===== Test: a model that learns to give its own input back: compile, train, resume, test, refusals (TOFIX222) =====
add_executable(test_input_as_answer
    tests/test_input_as_answer.cpp
)
target_link_libraries(test_input_as_answer PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_input_as_answer PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_input_as_answer)

# ===== Test: a test's rows by their error, and a page of them read again (TOFIX222) =====
add_executable(test_row_errors_presentation
    tests/test_row_errors_presentation.cpp
)
target_link_libraries(test_row_errors_presentation PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_row_errors_presentation)
add_test(NAME row_errors_presentation COMMAND test_row_errors_presentation)
add_executable(test_tested_rows
    tests/test_tested_rows.cpp
)
target_link_libraries(test_tested_rows PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_tested_rows PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_tested_rows)
add_executable(test_row_errors_view
    tests/test_row_errors_view.cpp
)
target_link_libraries(test_row_errors_view PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_row_errors_view PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui implot::implot SndFile::sndfile)
configure_training_executor_harness(test_row_errors_view)

# ===== Test: the Data Input's Columns page as data (TOFIX222) =====
add_executable(test_data_columns_presentation
    tests/test_data_columns_presentation.cpp
)
target_link_libraries(test_data_columns_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_columns_presentation PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_data_columns_presentation)

# ===== Test: the start of a table's file, read as the load reads it (TOFIX222) =====
add_executable(test_table_head
    tests/test_table_head.cpp
)
target_link_libraries(test_table_head PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_table_head PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_table_head)

# ===== Test: the Data Input's window drawn without one: its Columns page, what Apply writes, Undo (TOFIX222) =====
add_executable(test_data_input_dialog
    tests/test_data_input_dialog.cpp
)
target_link_libraries(test_data_input_dialog PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_input_dialog PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
target_compile_definitions(test_data_input_dialog PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
configure_training_executor_harness(test_data_input_dialog)

# ===== Test: the Data Loader as its screens show it: edits, what a setting means for the data, a row a pin (TOFIX222) =====
add_executable(test_data_loader_presentation
    tests/test_data_loader_presentation.cpp
)
target_link_libraries(test_data_loader_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_loader_presentation PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_data_loader_presentation)

# ===== Test: a batch for the screen: a cell a pin, the filler measured, and the rows a run's own batchers give (TOFIX222) =====
add_executable(test_batch_preview
    tests/test_batch_preview.cpp
)
target_link_libraries(test_batch_preview PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_batch_preview PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_batch_preview)

# ===== Test: the Data Loader's dialog drawn without a window: its tabs, what Apply writes, a pin and its wires, a batch (TOFIX222) =====
add_executable(test_data_loader_dialog
    tests/test_data_loader_dialog.cpp
)
target_link_libraries(test_data_loader_dialog PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_data_loader_dialog PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_data_loader_dialog)

# ===== Test: which rows make which batch: class balancing as a table's, every other loader setting, resume (TOFIX222) =====
add_executable(test_row_order
    tests/test_row_order.cpp
)
target_link_libraries(test_row_order PRIVATE cyxwiz-training-core)

# ===== Test: the Data Loader's settings on pictures, sounds and speech: rows and draws as recorded, batches made ahead (TOFIX222) =====
add_executable(test_media_loader
    tests/test_media_loader.cpp
)
target_link_libraries(test_media_loader PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_media_loader PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_media_loader)

# ===== Test: the Data Loader's settings on tables: in memory, on disk, sparse, token sequences, time series; rows as recorded (TOFIX222) =====
add_executable(test_table_loader
    tests/test_table_loader.cpp
)
target_link_libraries(test_table_loader PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_table_loader PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_table_loader)

# ===== Test: the batches of recordings with their texts: a table of Sound, Text, Category and Number list pins, order, resume, refusals (TOFIX251 251.12, TOFIX222) =====
add_executable(test_sounds_beside_texts
    tests/test_sounds_beside_texts.cpp
)
target_link_libraries(test_sounds_beside_texts PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sounds_beside_texts PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_sounds_beside_texts)

# ===== Test: the batches of the speech and matching-pairs examples, and of a file of one's own, as recorded (TOFIX222) =====
add_executable(test_sound_batches_recorded
    tests/test_sound_batches_recorded.cpp
)
target_link_libraries(test_sound_batches_recorded PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sound_batches_recorded PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
target_compile_definitions(test_sound_batches_recorded PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
configure_training_executor_harness(test_sound_batches_recorded)

# ===== Test: a graph on a table of recordings' named pins trains, resumes and is tested (TOFIX251 251.13) =====
add_executable(test_speech_training
    tests/test_speech_training.cpp
)
target_link_libraries(test_speech_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_speech_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_speech_training)

# ===== Test: two encoders that learn matching pairs train, stop, resume and are tested (TOFIX222) =====
add_executable(test_matching_pairs_training
    tests/test_matching_pairs_training.cpp
)
target_link_libraries(test_matching_pairs_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_matching_pairs_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_matching_pairs_training)

# ===== Test: one step of a matching pairs model, and what else reads such a model (TOFIX222) =====
add_executable(test_matching_pairs_model
    tests/test_matching_pairs_model.cpp
)
target_link_libraries(test_matching_pairs_model PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_matching_pairs_model PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_matching_pairs_model)

# ===== Test: a trained speech model speaks from its checkpoint folder alone (TOFIX251 251.18) =====
add_executable(test_speak_model
    tests/test_speak_model.cpp
)
target_link_libraries(test_speak_model PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_speak_model PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_speak_model)
target_compile_definitions(test_speak_model PRIVATE
    CYXWIZ_SPEAK_MEL_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/speak_mel_pytorch.json")

# ===== Test: a voice model with Conv1D on its characters and frames, 10 steps and speaking, against PyTorch (TOFIX251 251.20a) =====
add_executable(test_speech_conv_training
    tests/test_speech_conv_training.cpp
)
target_link_libraries(test_speech_conv_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_speech_conv_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_speech_conv_training)

# ===== Test: the recordings' pitch in a run: known pitches, a melody the text does not tell with and without it, resume (TOFIX251 251.20b) =====
add_executable(test_speech_pitch_training
    tests/test_speech_pitch_training.cpp
)
target_link_libraries(test_speech_pitch_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_speech_pitch_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_speech_pitch_training)

# Writes the Mels a trained speech model makes for its held-out recordings (TOFIX251 251.20b).
add_executable(tool_held_out_mels tests/tool_held_out_mels.cpp)
target_link_libraries(tool_held_out_mels PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(tool_held_out_mels PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui)
configure_training_executor_harness(tool_held_out_mels)

# ===== Test: the text to speech example: its corpus, 20 steps against PyTorch, trained and speaking (TOFIX251 251.20) =====
add_executable(test_tiny_tts_example
    tests/test_tiny_tts_example.cpp
)
target_link_libraries(test_tiny_tts_example PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_tiny_tts_example PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_tiny_tts_example)

# ===== Test: the same for the example that reads the recordings' pitch (TOFIX251 251.20b) =====
add_executable(test_tiny_tts_pitch_example
    tests/test_tiny_tts_example.cpp
)
target_compile_definitions(test_tiny_tts_pitch_example PRIVATE CYXWIZ_TINY_TTS_PITCH)
target_link_libraries(test_tiny_tts_pitch_example PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_tiny_tts_pitch_example PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_tiny_tts_pitch_example)

# ===== Test: the noise removal example: trained on its samples, then cleaning a voice and noises it never heard (TOFIX251 251.21d) =====
add_executable(test_noise_removal_example
    tests/test_noise_removal_example.cpp
)
target_link_libraries(test_noise_removal_example PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_noise_removal_example PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_noise_removal_example)

# ===== Test: the matching pairs examples: one graph in each form on one set, a short run, what length alone finds; --measure prints their figures (TOFIX222) =====
add_executable(test_matching_pairs_example
    tests/test_matching_pairs_example.cpp
)
target_link_libraries(test_matching_pairs_example PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_matching_pairs_example PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_matching_pairs_example)

# ===== Test: the example of pictures and texts: a caption finds its picture and a picture its caption; --measure prints the README's figures (TOFIX222) =====
add_executable(test_pictures_and_texts_example
    tests/test_pictures_and_texts_example.cpp
)
target_link_libraries(test_pictures_and_texts_example PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_pictures_and_texts_example PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_pictures_and_texts_example)

# ===== Test: the example of odd readings: a model of normal rows puts the odd ones on top by their error; --measure prints the README's figures (TOFIX222) =====
add_executable(test_odd_readings_example
    tests/test_odd_readings_example.cpp
)
target_link_libraries(test_odd_readings_example PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_odd_readings_example PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_odd_readings_example)

# ===== Test: the Speak window's jobs: load, speak, cancel, close, take turns (TOFIX251 251.19) =====
add_executable(test_speak_session
    tests/test_speak_session.cpp
)
target_link_libraries(test_speak_session PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_speak_session PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_speak_session)

# ===== Test: the noise removal model behind Clean a Recording: lengths, pieces, refusals (TOFIX251 251.21d) =====
add_executable(test_clean_model
    tests/test_clean_model.cpp
)
target_link_libraries(test_clean_model PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_clean_model PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui)
configure_training_executor_harness(test_clean_model)

# ===== Test: the jobs of the window Clean a Recording: clean, noise left in, compare, cancel, save (TOFIX251 251.21d) =====
add_executable(test_clean_session
    tests/test_clean_session.cpp
)
target_link_libraries(test_clean_session PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_clean_session PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_clean_session)

# ===== Test: what the window Clean a Recording says (TOFIX251 251.21d) =====
add_executable(test_clean_presentation
    tests/test_clean_presentation.cpp
)
target_link_libraries(test_clean_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_clean_presentation PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_clean_presentation)
add_test(NAME clean_presentation COMMAND test_clean_presentation)

# ===== Test: the jobs of the window Compare Voices: compare, compare again, refusals, cancel (TOFIX251 251.21e) =====
add_executable(test_compare_session
    tests/test_compare_session.cpp
)
target_link_libraries(test_compare_session PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_compare_session PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_compare_session)

# ===== Test: what the window Compare Voices says (TOFIX251 251.21e) =====
add_executable(test_compare_presentation
    tests/test_compare_presentation.cpp
)
target_link_libraries(test_compare_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_compare_presentation PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_compare_presentation)
add_test(NAME compare_presentation COMMAND test_compare_presentation)

# ===== Test: what the Speak window and a recording's preview say and draw (TOFIX251 251.19) =====
add_executable(test_sound_presentation
    tests/test_sound_presentation.cpp
)
target_link_libraries(test_sound_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sound_presentation PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_sound_presentation)

# ===== Test: audio graphs end to end: features on the run's device, [frames, bins] in every model layout, refusals (TOFIX251 251.5) =====
add_executable(test_audio_training
    tests/test_audio_training.cpp
)
target_link_libraries(test_audio_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_training)

# ===== Test: a graph that tells people apart: what it compiles to and every refusal by its words (TOFIX251 251.21e) =====
add_executable(test_speaker_graph_compile
    tests/test_speaker_graph_compile.cpp
)
target_link_libraries(test_speaker_graph_compile PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_speaker_graph_compile PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_speaker_graph_compile)

# ===== Test: the same graph trained against PyTorch, judged by the equal error rate, resumed; people apart end to end (TOFIX251 251.21e) =====
# fixtures/speaker_graph_pytorch.json, reference/generate_speaker_graph_fixtures.py
add_executable(test_speaker_graph_training
    tests/test_speaker_graph_training.cpp
)
target_link_libraries(test_speaker_graph_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_speaker_graph_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_speaker_graph_training)
if(MSVC)  # the node registry is built on the main thread
    target_link_options(test_speaker_graph_compile PRIVATE /STACK:4194304)
    target_link_options(test_speaker_graph_training PRIVATE /STACK:4194304)
endif()

# ===== Test: a saved sound model opens where its recordings are not loaded =====
add_executable(test_sound_model_without_data
    tests/test_sound_model_without_data.cpp
)
target_link_libraries(test_sound_model_without_data PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sound_model_without_data PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_sound_model_without_data)
if(MSVC)  # the node registry is built on the main thread
    target_link_options(test_sound_model_without_data PRIVATE /STACK:4194304)
endif()

# ===== Test: the audio clip policy: head, centre, random and whole clips, each clip's frames, lengths, replay (TOFIX251 251.7) =====
add_executable(test_audio_clip_policy
    tests/test_audio_clip_policy.cpp
)
target_link_libraries(test_audio_clip_policy PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_clip_policy PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_clip_policy)

# ===== Test: a sequence's path along a branched graph's edges, its length rule in closed form (TOFIX251 251.20a) =====
add_executable(test_sequence_paths tests/test_sequence_paths.cpp)
configure_training_executor_harness(test_sequence_paths)
add_test(NAME sequence_paths COMMAND test_sequence_paths)

# ===== Test: Conv1D sections in branched graphs against their layers run by hand, audio and rows (TOFIX251 251.10d audit) =====
add_executable(test_conv1d_branches
    tests/test_conv1d_branches.cpp
)
target_link_libraries(test_conv1d_branches PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_conv1d_branches PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_conv1d_branches)

# ===== Test: audio features scaled only by Normalize: per bin fitted on the Train clips and kept, per clip (TOFIX251 251.7) =====
add_executable(test_audio_normalize
    tests/test_audio_normalize.cpp
)
target_link_libraries(test_audio_normalize PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_normalize PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_normalize)

# ===== Test: delta features on the audio feature nodes: blocks, each clip's own frames, Normalize, masks (TOFIX251 251.10c) =====
add_executable(test_audio_deltas
    tests/test_audio_deltas.cpp
)
target_link_libraries(test_audio_deltas PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_audio_deltas PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_deltas)

# ===== Test: Kaldi Filterbank and Chroma nodes, pre-emphasis, PCEN, extra values per frame (TOFIX251 251.21a) =====
add_executable(test_audio_feature_options
    tests/test_audio_feature_options.cpp
)
target_link_libraries(test_audio_feature_options PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_audio_feature_options PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_feature_options)

# ===== Test: the Voice Activity node: the recordings without their silence, before a clip is cut (TOFIX251 251.21b) =====
add_executable(test_audio_voice_activity
    tests/test_audio_voice_activity.cpp
)
target_link_libraries(test_audio_voice_activity PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_audio_voice_activity PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_voice_activity)

# ===== Test: Even Out the Level, each recording brought to one level when it is prepared, its order with Voice Activity, the set's key, Normalize's statistics after it (TOFIX137) =====
add_executable(test_even_level
    tests/test_even_level.cpp
)
target_link_libraries(test_even_level PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_even_level PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_even_level)

# ===== Test: Row Filters over recordings and pictures: who is left out of which part, by condition and by name (TOFIX137) =====
add_executable(test_media_row_filter
    tests/test_media_row_filter.cpp
)
target_link_libraries(test_media_row_filter PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_media_row_filter PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_media_row_filter)

# ===== Test: Data Studio > Prepare > Recipe for recordings and pictures: its rows, moves, additions, filters, Leave out, Fix in Prepare (TOFIX137) =====
add_executable(test_recipe_presentation
    tests/test_recipe_presentation.cpp
)
target_link_libraries(test_recipe_presentation PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_recipe_presentation PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_recipe_presentation)

# ===== Test: the Audio Augmentation's recorded noise and rooms, and made rooms, on Train clips (TOFIX251 251.21a) =====
add_executable(test_audio_augmentation_recordings
    tests/test_audio_augmentation_recordings.cpp
)
target_link_libraries(test_audio_augmentation_recordings PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_audio_augmentation_recordings PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_augmentation_recordings)

# ===== Test: a graph that takes noise out of recordings: its batches' sounds, a draw that stays for Validation and Test, the SI-SDR gain in training and Run Test, resume, one clip through a checkpoint (TOFIX251 251.21d) =====
add_executable(test_noise_removal_training
    tests/test_noise_removal_training.cpp
)
target_link_libraries(test_noise_removal_training PRIVATE cyxwiz-engine-lib cyxwiz-build-info)
target_link_libraries(test_noise_removal_training PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_noise_removal_training)

# Audio data-path benchmark (TOFIX251 251.8): manifest, prepared set, epochs.
add_executable(cyxwiz-bench-audio-data tests/tool_bench_audio_data.cpp)
target_include_directories(cyxwiz-bench-audio-data PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(cyxwiz-bench-audio-data PRIVATE cyxwiz-engine-lib)
target_link_libraries(cyxwiz-bench-audio-data PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(cyxwiz-bench-audio-data)

# ===== Test: the prepared audio set: kept once in cache/audio, read by every run of the same settings (TOFIX251 251.8) =====
add_executable(test_prepared_audio_set
    tests/test_prepared_audio_set.cpp
)
target_link_libraries(test_prepared_audio_set PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_prepared_audio_set PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_prepared_audio_set)

# ===== Test: what an audio run's checkpoint records of its features, and Run Test, warm start and resume reading it (TOFIX251 251.6) =====
add_executable(test_audio_preparation
    tests/test_audio_preparation.cpp
)
target_link_libraries(test_audio_preparation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_audio_preparation PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui SndFile::sndfile)
configure_training_executor_harness(test_audio_preparation)

# ===== Test: class weights in the run's label policy for every kind of data, against PyTorch (TOFIX242 2.4c) =====
add_executable(test_class_weights
    tests/test_class_weights.cpp
)
target_link_libraries(test_class_weights PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_class_weights PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui)
configure_training_executor_harness(test_class_weights)

# ===== Test: the run's role transform for every kind of data (target form, stratified regression, Smoke Run table), against PyTorch (TOFIX242 2.4d) =====
add_executable(test_role_transform
    tests/test_role_transform.cpp
)
target_link_libraries(test_role_transform PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_role_transform PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui)
configure_training_executor_harness(test_role_transform)

# ===== Test: Run Test reads the trained run's labels for every kind of data, against PyTorch's class weights (TOFIX242 2.4e) =====
add_executable(test_run_test_trained_labels
    tests/test_run_test_trained_labels.cpp
)
target_link_libraries(test_run_test_trained_labels PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_run_test_trained_labels PRIVATE cyxwiz-image-cv ${OpenCV_LIBS} imgui::imgui)
configure_training_executor_harness(test_run_test_trained_labels)

# ===== Test: Text Preflight Node Validation =====
add_executable(test_text_preflight_nodes
    tests/test_text_preflight_nodes.cpp
)
target_link_libraries(test_text_preflight_nodes PRIVATE cyxwiz-engine-lib)

target_include_directories(test_text_preflight_nodes PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_preflight_nodes PRIVATE
    imgui::imgui
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_text_preflight_nodes PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_preflight_nodes PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Studio Debugger Contracts =====
add_executable(test_debugger_contracts
    tests/test_debugger_contracts.cpp
    src/core/debug_smoke_sample_selector.cpp
    src/core/debug_support_bundle_builder.cpp
    src/core/debug_windows_crash_importer.cpp
)
target_link_libraries(test_debugger_contracts PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_debugger_contracts PRIVATE cyxwiz-training-core)

target_include_directories(test_debugger_contracts PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_debugger_contracts PRIVATE
    Arrow::arrow_shared
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_debugger_contracts PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_debugger_contracts PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Studio Debugger Presentation (TOFIX128) =====
add_executable(test_studio_compare_presentation
    tests/test_studio_compare_presentation.cpp
    src/core/studio_compare_presentation.cpp
)

add_executable(test_studio_debugger_presentation
    tests/test_studio_debugger_presentation.cpp
)
add_executable(test_studio_visuals_presentation tests/test_studio_visuals_presentation.cpp)
target_include_directories(test_studio_visuals_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_studio_visuals_presentation PRIVATE cyxwiz-engine-lib cyxwiz-backend
    imgui::imgui nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
set_target_properties(test_studio_visuals_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME studio_visuals_presentation COMMAND test_studio_visuals_presentation)
add_executable(test_studio_result_trace tests/test_studio_result_trace.cpp)
target_include_directories(test_studio_result_trace PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_studio_result_trace PRIVATE cyxwiz-engine-lib cyxwiz-backend
    imgui::imgui nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
set_target_properties(test_studio_result_trace PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME studio_result_trace COMMAND test_studio_result_trace)
target_link_libraries(test_studio_debugger_presentation PRIVATE cyxwiz-engine-lib)

target_include_directories(test_studio_debugger_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_studio_debugger_presentation PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_studio_debugger_presentation PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_studio_debugger_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Studio Debugger layer views (TOFIX178 6.2) =====
add_executable(test_layer_view_presentation
    tests/test_layer_view_presentation.cpp
)
target_link_libraries(test_layer_view_presentation PRIVATE cyxwiz-engine-lib)

target_include_directories(test_layer_view_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_layer_view_presentation PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    fmt::fmt
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_layer_view_presentation PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_layer_view_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: NAS mutations keep the graph connected =====
add_executable(test_nas_mutation
    tests/test_nas_mutation.cpp
)
target_link_libraries(test_nas_mutation PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_nas_mutation)
set_target_properties(test_nas_mutation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Nodes panel Favourites and Recent (Engine settings, registry) =====
add_executable(test_nodes_panel_user_nodes
    tests/test_nodes_panel_user_nodes.cpp
)
target_link_libraries(test_nodes_panel_user_nodes PRIVATE cyxwiz-engine-lib)
target_include_directories(test_nodes_panel_user_nodes PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_nodes_panel_user_nodes PRIVATE cyxwiz-protocol imgui::imgui nlohmann_json::nlohmann_json
                      spdlog::spdlog fmt::fmt cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_nodes_panel_user_nodes PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_nodes_panel_user_nodes PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_nodes_panel_user_nodes COMMAND test_nodes_panel_user_nodes)

# ===== Test: the Nodes panel's model (filters, groups, search, tooltip; TOFIX129) =====
add_executable(test_nodes_panel_presentation
    tests/test_nodes_panel_presentation.cpp
)
target_link_libraries(test_nodes_panel_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_nodes_panel_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_nodes_panel_presentation PRIVATE cyxwiz-protocol imgui::imgui nlohmann_json::nlohmann_json
                      spdlog::spdlog fmt::fmt cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_nodes_panel_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_nodes_panel_presentation PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_nodes_panel_presentation COMMAND test_nodes_panel_presentation)

# ===== Test: the Pattern Browser's model (chips, list, insert words, Save selection; TOFIX178 4e) =====
add_executable(test_pattern_browser_presentation
    tests/test_pattern_browser_presentation.cpp
)
target_link_libraries(test_pattern_browser_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_pattern_browser_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_pattern_browser_presentation PRIVATE nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_pattern_browser_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_pattern_browser_presentation PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_pattern_browser_presentation COMMAND test_pattern_browser_presentation)

# ===== Test: Saved Text Smoke Graph Patterns =====
add_executable(test_text_smoke_graph_patterns
    tests/test_text_smoke_graph_patterns.cpp
)

target_include_directories(test_text_smoke_graph_patterns PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_text_smoke_graph_patterns PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_text_smoke_graph_patterns PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_text_smoke_graph_patterns PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Label Column Resolver =====
add_executable(test_label_column_resolver
    tests/test_label_column_resolver.cpp
)

target_include_directories(test_label_column_resolver PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_label_column_resolver PRIVATE
    Arrow::arrow_shared
)

if(WIN32)
    target_compile_definitions(test_label_column_resolver PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_label_column_resolver PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Properties Truth Resolver =====
add_executable(test_properties_truth
    tests/test_properties_truth.cpp
)
target_link_libraries(test_properties_truth PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_properties_truth PRIVATE cyxwiz-training-core)

target_include_directories(test_properties_truth PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_properties_truth PRIVATE
    imgui::imgui
)

if(WIN32)
    target_compile_definitions(test_properties_truth PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_properties_truth PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Node presets (TOFIX129 A7-2) =====
add_executable(test_node_presets
    tests/test_node_presets.cpp
)
target_link_libraries(test_node_presets PRIVATE cyxwiz-engine-lib)

target_include_directories(test_node_presets PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_node_presets PRIVATE
    imgui::imgui
    nlohmann_json::nlohmann_json
)

if(WIN32)
    target_compile_definitions(test_node_presets PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_node_presets PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME node_presets_contract COMMAND test_node_presets)

# ===== Test: spatial (CNN) layers against PyTorch (TOFIX140 A1) =====
# Sequence-tag metrics on the device (TOFIX140 F3).
add_executable(test_sequence_tag_metrics
    tests/test_sequence_tag_metrics.cpp
)

target_include_directories(test_sequence_tag_metrics PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src
)

target_link_libraries(test_sequence_tag_metrics PRIVATE
    cyxwiz-backend
)

add_test(NAME sequence_tag_metrics COMMAND test_sequence_tag_metrics)

add_executable(test_computation_truth_spatial_layers
    tests/computation_truth/test_computation_truth_spatial_layers.cpp
)

target_include_directories(test_computation_truth_spatial_layers PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)

target_link_libraries(test_computation_truth_spatial_layers PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

set(CYXWIZ_SPATIAL_LAYERS_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/spatial_layers_pytorch.json"
)

add_custom_target(copy_test_computation_truth_spatial_layers_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_spatial_layers>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_SPATIAL_LAYERS_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_spatial_layers>/computation_truth_fixtures/spatial_layers_pytorch.json"
    SOURCES "${CYXWIZ_SPATIAL_LAYERS_PYTORCH_FIXTURE}"
    VERBATIM
)

add_dependencies(test_computation_truth_spatial_layers
    copy_test_computation_truth_spatial_layers_fixture
)

if(WIN32)
    target_compile_definitions(test_computation_truth_spatial_layers PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_computation_truth_spatial_layers PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: dropout between stacked recurrent layers, PyTorch's rules (TOFIX242 2.5c, BE-18) =====
set(CYXWIZ_RECURRENT_DROPOUT_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/recurrent_dropout_pytorch.json"
)
add_executable(test_computation_truth_recurrent_dropout
    tests/computation_truth/test_computation_truth_recurrent_dropout.cpp
)
target_link_libraries(test_computation_truth_recurrent_dropout PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_recurrent_dropout PRIVATE
    CYXWIZ_RECURRENT_DROPOUT_FIXTURE="${CYXWIZ_RECURRENT_DROPOUT_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_recurrent_dropout_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_recurrent_dropout>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_RECURRENT_DROPOUT_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_recurrent_dropout>/computation_truth_fixtures/recurrent_dropout_pytorch.json"
    SOURCES "${CYXWIZ_RECURRENT_DROPOUT_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_recurrent_dropout copy_test_computation_truth_recurrent_dropout_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_recurrent_dropout PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_recurrent_dropout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: recurrent final and initial states against PyTorch (TOFIX242 2.5b, BE-19) =====
set(CYXWIZ_RECURRENT_STATES_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/recurrent_states_pytorch.json"
)
add_executable(test_computation_truth_recurrent_states
    tests/computation_truth/test_computation_truth_recurrent_states.cpp
)
target_include_directories(test_computation_truth_recurrent_states PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_recurrent_states PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_recurrent_states PRIVATE
    CYXWIZ_RECURRENT_STATES_FIXTURE="${CYXWIZ_RECURRENT_STATES_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_recurrent_states_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_recurrent_states>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_RECURRENT_STATES_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_recurrent_states>/computation_truth_fixtures/recurrent_states_pytorch.json"
    SOURCES "${CYXWIZ_RECURRENT_STATES_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_recurrent_states copy_test_computation_truth_recurrent_states_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_recurrent_states PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_recurrent_states PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: attention over padded token rows against each row alone (TOFIX242 2.5g) =====
# and against PyTorch's nn.MultiheadAttention(key_padding_mask) (2.5j)
set(CYXWIZ_ATTENTION_PADDING_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/attention_padding_pytorch.json"
)
add_executable(test_computation_truth_attention_padding
    tests/computation_truth/test_computation_truth_attention_padding.cpp
)
target_include_directories(test_computation_truth_attention_padding PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_attention_padding PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_attention_padding PRIVATE
    CYXWIZ_ATTENTION_PADDING_FIXTURE="${CYXWIZ_ATTENTION_PADDING_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_attention_padding_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_attention_padding>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_ATTENTION_PADDING_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_attention_padding>/computation_truth_fixtures/attention_padding_pytorch.json"
    SOURCES "${CYXWIZ_ATTENTION_PADDING_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_attention_padding copy_test_computation_truth_attention_padding_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_attention_padding PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_attention_padding PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: pooling over time that reads each row's length (TOFIX251 251.10a) =====
# SequencePoolLayer / SequencePoolModule (cyxwiz/layers/pooling.h) behind Global
# Avg Pool (mean, mean and std) and Global Max Pool on padded sequences, against
# PyTorch's masked mean / max / std (reference/generate_sequence_pool_fixtures.py).
set(CYXWIZ_SEQUENCE_POOL_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sequence_pool_pytorch.json"
)
add_executable(test_computation_truth_sequence_pool
    tests/computation_truth/test_computation_truth_sequence_pool.cpp
)
target_include_directories(test_computation_truth_sequence_pool PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_sequence_pool PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_sequence_pool PRIVATE
    CYXWIZ_SEQUENCE_POOL_FIXTURE="${CYXWIZ_SEQUENCE_POOL_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_sequence_pool_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_sequence_pool>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_SEQUENCE_POOL_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_sequence_pool>/computation_truth_fixtures/sequence_pool_pytorch.json"
    SOURCES "${CYXWIZ_SEQUENCE_POOL_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_sequence_pool copy_test_computation_truth_sequence_pool_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_sequence_pool PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_sequence_pool PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: the Length Regulator (TOFIX251 251.16) =====
# LengthRegulatorModule (cyxwiz/sequential.h): token vectors repeated by their
# durations in frames, against torch.repeat_interleave per row and its
# autograd, and the Speak rule on a duration head's prediction
# (reference/generate_length_regulator_fixtures.py).
set(CYXWIZ_LENGTH_REGULATOR_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/length_regulator_pytorch.json"
)
add_executable(test_computation_truth_length_regulator
    tests/computation_truth/test_computation_truth_length_regulator.cpp
)
target_include_directories(test_computation_truth_length_regulator PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_length_regulator PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_length_regulator PRIVATE
    CYXWIZ_LENGTH_REGULATOR_FIXTURE="${CYXWIZ_LENGTH_REGULATOR_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_length_regulator_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_length_regulator>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_LENGTH_REGULATOR_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_length_regulator>/computation_truth_fixtures/length_regulator_pytorch.json"
    SOURCES "${CYXWIZ_LENGTH_REGULATOR_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_length_regulator copy_test_computation_truth_length_regulator_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_length_regulator PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_length_regulator PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: the Duration Average (TOFIX251 251.20b) =====
# DurationAverageModule (cyxwiz/sequential.h): one value per frame averaged over
# each token's frames, against float64 slices in PyTorch
# (reference/generate_duration_average_fixtures.py).
set(CYXWIZ_DURATION_AVERAGE_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/duration_average_pytorch.json"
)
add_executable(test_computation_truth_duration_average
    tests/computation_truth/test_computation_truth_duration_average.cpp
)
target_include_directories(test_computation_truth_duration_average PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_duration_average PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_duration_average PRIVATE
    CYXWIZ_DURATION_AVERAGE_FIXTURE="${CYXWIZ_DURATION_AVERAGE_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_duration_average_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_duration_average>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_DURATION_AVERAGE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_duration_average>/computation_truth_fixtures/duration_average_pytorch.json"
    SOURCES "${CYXWIZ_DURATION_AVERAGE_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_duration_average copy_test_computation_truth_duration_average_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_duration_average PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_duration_average PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Monotonic Alignment (TOFIX251 251.16a) =====
# MonotonicAlignmentModule (cyxwiz/sequential.h): monotonic alignment search on
# the device, against the straight VITS loops in NumPy float32 fed the same
# score, Grad-TTS's log prior for the score, and the templates case
# (reference/generate_monotonic_alignment_fixtures.py).
set(CYXWIZ_MONOTONIC_ALIGNMENT_REFERENCE_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/monotonic_alignment_reference.json"
)
add_executable(test_computation_truth_monotonic_alignment
    tests/computation_truth/test_computation_truth_monotonic_alignment.cpp
)
target_include_directories(test_computation_truth_monotonic_alignment PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_monotonic_alignment PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_monotonic_alignment PRIVATE
    CYXWIZ_MONOTONIC_ALIGNMENT_FIXTURE="${CYXWIZ_MONOTONIC_ALIGNMENT_REFERENCE_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_monotonic_alignment_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_monotonic_alignment>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_MONOTONIC_ALIGNMENT_REFERENCE_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_monotonic_alignment>/computation_truth_fixtures/monotonic_alignment_reference.json"
    SOURCES "${CYXWIZ_MONOTONIC_ALIGNMENT_REFERENCE_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_monotonic_alignment copy_test_computation_truth_monotonic_alignment_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_monotonic_alignment PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_monotonic_alignment PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: time to event, the Cox Loss and the C-index (TOFIX269 269.1) =====
# CoxLoss (core/cox_loss.h): Breslow's partial likelihood over a batch and its
# gradient against torch's autograd; ConcordanceIndex (core/concordance_index.h)
# against lifelines' concordance_index, strata included
# (reference/generate_time_to_event_fixtures.py).
set(CYXWIZ_TIME_TO_EVENT_FIXTURE_FILE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/time_to_event_pytorch_lifelines.json"
)
add_executable(test_computation_truth_time_to_event
    tests/computation_truth/test_computation_truth_time_to_event.cpp
)
target_link_libraries(test_computation_truth_time_to_event PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-training-core
)
target_compile_definitions(test_computation_truth_time_to_event PRIVATE
    CYXWIZ_TIME_TO_EVENT_FIXTURE="${CYXWIZ_TIME_TO_EVENT_FIXTURE_FILE}"
)
add_custom_target(copy_test_computation_truth_time_to_event_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_time_to_event>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_TIME_TO_EVENT_FIXTURE_FILE}"
        "$<TARGET_FILE_DIR:test_computation_truth_time_to_event>/computation_truth_fixtures/time_to_event_pytorch_lifelines.json"
    SOURCES "${CYXWIZ_TIME_TO_EVENT_FIXTURE_FILE}"
    VERBATIM
)
add_dependencies(test_computation_truth_time_to_event copy_test_computation_truth_time_to_event_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_time_to_event PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_link_options(test_computation_truth_time_to_event PRIVATE /STACK:4194304)
endif()
set_target_properties(test_computation_truth_time_to_event PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: the Cox Model's L1 share (TOFIX274 274.3) =====
# FitCoxModel with an L1 part (core/cox_model.cpp, plain C++, nothing else
# linked) against the test's own partial likelihood and gradient (Efron,
# Breslow): optimality to 1e-8, a proximal gradient solver within 1e-6, exact
# zeros, L1 share 0 the same fit as the setting left out, the non-zero set's
# standard errors.
add_executable(test_cox_model_l1 tests/test_cox_model_l1.cpp src/core/cox_model.cpp)
target_include_directories(test_cox_model_l1 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_cox_model_l1 PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_cox_model_l1 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME cox_model_l1 COMMAND test_cox_model_l1)

# ===== Test: the Conv1D section's windows reading each row's length (TOFIX251 251.10b) =====
# Conv1DModule (dilation, groups), MaxPool1DModule, AvgPool1DModule and the
# section's closing SequencePoolModule on padded [L,C,N] batches, against
# PyTorch's conv1d / max_pool1d / avg_pool1d on each row alone
# (reference/generate_sequence_window_fixtures.py).
set(CYXWIZ_SEQUENCE_WINDOW_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sequence_window_pytorch.json"
)
add_executable(test_computation_truth_sequence_windows
    tests/computation_truth/test_computation_truth_sequence_windows.cpp
)
target_include_directories(test_computation_truth_sequence_windows PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_sequence_windows PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_sequence_windows PRIVATE
    CYXWIZ_SEQUENCE_WINDOW_FIXTURE="${CYXWIZ_SEQUENCE_WINDOW_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_sequence_windows_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_sequence_windows>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_SEQUENCE_WINDOW_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_sequence_windows>/computation_truth_fixtures/sequence_window_pytorch.json"
    SOURCES "${CYXWIZ_SEQUENCE_WINDOW_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_sequence_windows copy_test_computation_truth_sequence_windows_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_sequence_windows PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_sequence_windows PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Batch Norm inside a Conv1D section against PyTorch (TOFIX251 251.10d) =====
# SequenceBatchNormModule on [L, C, N] vs torch.nn.BatchNorm1d on the real
# steps of a padded batch (float64): training and evaluation batches with
# their running statistics, a Conv1D -> Batch Norm -> pool section; the
# padding's value never changes a bit; the R = 1 and R = 0 rules.
set(CYXWIZ_SEQUENCE_BATCHNORM_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sequence_batchnorm_pytorch.json")
add_executable(test_computation_truth_sequence_batchnorm
    tests/computation_truth/test_computation_truth_sequence_batchnorm.cpp
)
target_include_directories(test_computation_truth_sequence_batchnorm PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_sequence_batchnorm PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_sequence_batchnorm PRIVATE
    CYXWIZ_SEQUENCE_BATCHNORM_FIXTURE="${CYXWIZ_SEQUENCE_BATCHNORM_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_sequence_batchnorm_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_sequence_batchnorm>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_SEQUENCE_BATCHNORM_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_sequence_batchnorm>/computation_truth_fixtures/sequence_batchnorm_pytorch.json"
    SOURCES "${CYXWIZ_SEQUENCE_BATCHNORM_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_sequence_batchnorm copy_test_computation_truth_sequence_batchnorm_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_sequence_batchnorm PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_sequence_batchnorm PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: LSTM / GRU modules against PyTorch (TOFIX140 recurrent on the device) =====
set(CYXWIZ_RECURRENT_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/recurrent_pytorch.json"
)
add_executable(test_computation_truth_recurrent
    tests/computation_truth/test_computation_truth_recurrent.cpp
)
target_include_directories(test_computation_truth_recurrent PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_recurrent PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_recurrent PRIVATE
    CYXWIZ_RECURRENT_FIXTURE="${CYXWIZ_RECURRENT_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_recurrent_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_recurrent>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_RECURRENT_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_recurrent>/computation_truth_fixtures/recurrent_pytorch.json"
    SOURCES "${CYXWIZ_RECURRENT_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_recurrent copy_test_computation_truth_recurrent_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_recurrent PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_recurrent PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: dataset picker wording (TOFIX140 A, one data entry point) =====
add_executable(test_dataset_picker_presentation
    tests/test_dataset_picker_presentation.cpp
)
target_link_libraries(test_dataset_picker_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_dataset_picker_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_dataset_picker_presentation PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME dataset_picker_presentation COMMAND test_dataset_picker_presentation)

# ===== Test: Data Studio shell model (TOFIX148 step 3) =====
add_executable(test_data_studio_presentation
    tests/test_data_studio_presentation.cpp
)
target_link_libraries(test_data_studio_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_studio_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_data_studio_presentation PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME data_studio_presentation COMMAND test_data_studio_presentation)

# ===== Test: Training Dashboard report windows (TOFIX178 1.8i) =====
add_executable(test_training_report_window tests/test_training_report_window.cpp)
target_include_directories(test_training_report_window PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_training_report_window PRIVATE cyxwiz-backend)
set_target_properties(test_training_report_window PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME training_report_window COMMAND test_training_report_window)

# ===== Test: dataset lineage (TOFIX148 Publish) =====
add_executable(test_dataset_lineage
    tests/test_dataset_lineage.cpp
)
target_link_libraries(test_dataset_lineage PRIVATE cyxwiz-engine-lib)
target_include_directories(test_dataset_lineage PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_dataset_lineage PRIVATE cyxwiz-training-core nlohmann_json::nlohmann_json)
set_target_properties(test_dataset_lineage PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME dataset_lineage COMMAND test_dataset_lineage)

# ===== Test: Data Studio Publish (TOFIX148) =====
add_executable(test_data_studio_publish
    tests/test_data_studio_publish.cpp
)
target_link_libraries(test_data_studio_publish PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_studio_publish PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_data_studio_publish PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME data_studio_publish COMMAND test_data_studio_publish)

# ===== Test: Data Studio Results (TOFIX148 job 7) =====
add_executable(test_data_studio_results
    tests/test_data_studio_results.cpp
)
target_link_libraries(test_data_studio_results PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_studio_results PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_data_studio_results PRIVATE Arrow::arrow_shared nlohmann_json::nlohmann_json)
set_target_properties(test_data_studio_results PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME data_studio_results COMMAND test_data_studio_results)

# ===== Test: Data Studio Validate (TOFIX148 D4) =====
add_executable(test_data_studio_checks
    tests/test_data_studio_checks.cpp
)
target_link_libraries(test_data_studio_checks PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_studio_checks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_data_studio_checks PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME data_studio_checks COMMAND test_data_studio_checks)

# ===== Test: Data Studio ML readiness (TOFIX148 step 3) =====
add_executable(test_ml_readiness
    tests/test_ml_readiness.cpp
)
target_link_libraries(test_ml_readiness PRIVATE cyxwiz-engine-lib)
target_include_directories(test_ml_readiness PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_ml_readiness PRIVATE Arrow::arrow_shared Parquet::parquet_shared duckdb spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_ml_readiness PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_ml_readiness PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME ml_readiness COMMAND test_ml_readiness)

# ===== Test: hypothesis-test distributions against scipy (TOFIX140 analysis panels) =====
add_executable(test_data_analyzer_distributions
    tests/test_data_analyzer_distributions.cpp
)
target_link_libraries(test_data_analyzer_distributions PRIVATE cyxwiz-engine-lib)
target_include_directories(test_data_analyzer_distributions PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_data_analyzer_distributions PRIVATE spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_data_analyzer_distributions PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_data_analyzer_distributions PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME data_analyzer_distributions COMMAND test_data_analyzer_distributions)

# ===== Test: per-class probabilities kept by the Test step for ROC / PR (TOFIX140) =====
add_executable(test_classification_probabilities
    tests/test_classification_probabilities.cpp
)
target_include_directories(test_classification_probabilities PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_classification_probabilities PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_classification_probabilities PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_classification_probabilities PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME classification_probabilities COMMAND test_classification_probabilities)

# ===== Test: multi-class ROC / PR skip a class with no test sample (TOFIX140) =====
add_executable(test_one_vs_rest_curves
    tests/test_one_vs_rest_curves.cpp
)
target_link_libraries(test_one_vs_rest_curves PRIVATE cyxwiz-engine-lib)
target_include_directories(test_one_vs_rest_curves PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_one_vs_rest_curves PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_one_vs_rest_curves PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_one_vs_rest_curves PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME one_vs_rest_curves COMMAND test_one_vs_rest_curves)

# ===== Test: the data budget leaves the device room (TOFIX157 A1) =====
add_executable(test_data_budget tests/test_data_budget.cpp)
if(WIN32)
    target_compile_definitions(test_data_budget PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_data_budget PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME data_budget COMMAND test_data_budget)

# ===== Test: where the palettes put a node (TOFIX157) =====
add_executable(test_node_palette tests/test_node_palette.cpp)
target_link_libraries(test_node_palette PRIVATE cyxwiz-engine-lib)
target_include_directories(test_node_palette PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_node_palette PRIVATE nlohmann_json::nlohmann_json imgui::imgui)
if(WIN32)
    target_compile_definitions(test_node_palette PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_node_palette PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME node_palette COMMAND test_node_palette)

# ===== Test: console text a 16-bit font can draw (TOFIX157) =====
add_executable(test_drawable_text tests/test_drawable_text.cpp)
target_link_libraries(test_drawable_text PRIVATE imgui::imgui)
if(WIN32)
    target_compile_definitions(test_drawable_text PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_drawable_text PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME drawable_text COMMAND test_drawable_text)

# ===== Test: kept tests, a test's rows saved as a project file (TOFIX157) =====
add_executable(test_kept_tests
    tests/test_kept_tests.cpp
)
target_link_libraries(test_kept_tests PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_kept_tests PRIVATE Arrow::arrow_shared Parquet::parquet_shared)
if(WIN32)
    target_compile_definitions(test_kept_tests PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_kept_tests PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME kept_tests COMMAND test_kept_tests)

# ===== Test: the test run's per-sample results as a table (TOFIX140 ROC / PR) =====
add_executable(test_test_predictions_table
    tests/test_test_predictions_table.cpp
)
target_link_libraries(test_test_predictions_table PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_test_predictions_table PRIVATE Arrow::arrow_shared)
if(WIN32)
    target_compile_definitions(test_test_predictions_table PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_test_predictions_table PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME test_predictions_table COMMAND test_test_predictions_table)

# ===== Test: Asset Browser light preview (TOFIX140) =====
add_executable(test_asset_tree tests/test_asset_tree.cpp src/core/asset_tree.cpp)
target_include_directories(test_asset_tree PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_asset_tree PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME asset_tree COMMAND test_asset_tree)

add_executable(test_asset_preview
    tests/test_asset_preview.cpp
)
target_link_libraries(test_asset_preview PRIVATE cyxwiz-engine-lib)
target_include_directories(test_asset_preview PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_asset_preview PRIVATE Arrow::arrow_shared Parquet::parquet_shared spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_asset_preview PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_asset_preview PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME asset_preview COMMAND test_asset_preview)

# ===== Test: the sound player, on a device that plays nothing (TOFIX251 251.19) =====
add_executable(test_audio_player tests/test_audio_player.cpp)
target_link_libraries(test_audio_player PRIVATE cyxwiz-engine-lib)
target_include_directories(test_audio_player PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_audio_player PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME audio_player COMMAND test_audio_player)

# ===== Test: a loaded dataset's first rows for the Table Viewer (TOFIX140) =====
add_executable(test_dataset_table_slice
    tests/test_dataset_table_slice.cpp
)
target_link_libraries(test_dataset_table_slice PRIVATE cyxwiz-engine-lib)
target_include_directories(test_dataset_table_slice PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_dataset_table_slice PRIVATE Arrow::arrow_shared spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_dataset_table_slice PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_dataset_table_slice PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME dataset_table_slice COMMAND test_dataset_table_slice)

# ===== Test: the Table Viewer grid's sort, filter and Find counts off the UI thread (TOFIX159) =====
add_executable(test_table_grid_rows
    tests/test_table_grid_rows.cpp
)
target_link_libraries(test_table_grid_rows PRIVATE cyxwiz-engine-lib)
target_include_directories(test_table_grid_rows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_table_grid_rows PRIVATE spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_table_grid_rows PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_table_grid_rows PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME table_grid_rows COMMAND test_table_grid_rows)

# ===== Test: what loaded data holds, shared buffers counted once (TOFIX160 P1) =====
add_executable(test_loaded_data_report
    tests/test_loaded_data_report.cpp
)
target_link_libraries(test_loaded_data_report PRIVATE cyxwiz-engine-lib)
target_include_directories(test_loaded_data_report PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_loaded_data_report PRIVATE Arrow::arrow_shared)
if(WIN32)
    target_compile_definitions(test_loaded_data_report PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_loaded_data_report PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME loaded_data_report COMMAND test_loaded_data_report)

# ===== Test: the prepared-data caches' prune rule (TOFIX160 P7) =====
add_executable(test_cache_prune tests/test_cache_prune.cpp)
target_include_directories(test_cache_prune PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_cache_prune PRIVATE cyxwiz-training-core spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_cache_prune PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_cache_prune PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME cache_prune COMMAND test_cache_prune)

# ===== Test: Preferences > Storage's caches (TOFIX160 P7) =====
add_executable(test_storage_caches tests/test_storage_caches.cpp)
target_link_libraries(test_storage_caches PRIVATE cyxwiz-engine-lib)
target_include_directories(test_storage_caches PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_storage_caches PRIVATE cyxwiz-training-core nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
if(WIN32)
    target_compile_definitions(test_storage_caches PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_storage_caches PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME storage_caches COMMAND test_storage_caches)

# ===== Test: host LinearAlgebra API against torch.linalg (TOFIX140 linear algebra on the device) =====
set(CYXWIZ_LINEAR_ALGEBRA_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/linear_algebra_pytorch.json"
)
add_executable(test_computation_truth_linear_algebra
    tests/computation_truth/test_computation_truth_linear_algebra.cpp
)
target_include_directories(test_computation_truth_linear_algebra PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_linear_algebra PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_linear_algebra PRIVATE
    CYXWIZ_LINEAR_ALGEBRA_FIXTURE="${CYXWIZ_LINEAR_ALGEBRA_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_linear_algebra_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_linear_algebra>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_LINEAR_ALGEBRA_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_linear_algebra>/computation_truth_fixtures/linear_algebra_pytorch.json"
    SOURCES "${CYXWIZ_LINEAR_ALGEBRA_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_linear_algebra copy_test_computation_truth_linear_algebra_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_linear_algebra PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_linear_algebra PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: DataTransform against PyTorch references of scikit-learn / scipy (TOFIX140 data transforms on the device) =====
set(CYXWIZ_DATA_TRANSFORM_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/data_transform_pytorch.json"
)
add_executable(test_computation_truth_data_transform
    tests/computation_truth/test_computation_truth_data_transform.cpp
)
target_include_directories(test_computation_truth_data_transform PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_data_transform PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_data_transform PRIVATE
    CYXWIZ_DATA_TRANSFORM_FIXTURE="${CYXWIZ_DATA_TRANSFORM_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_data_transform_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_data_transform>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_DATA_TRANSFORM_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_data_transform>/computation_truth_fixtures/data_transform_pytorch.json"
    SOURCES "${CYXWIZ_DATA_TRANSFORM_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_data_transform copy_test_computation_truth_data_transform_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_data_transform PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_data_transform PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# cyxwiz::StatisticalTests against scipy / statsmodels (TOFIX129 D3).
set(CYXWIZ_STATISTICAL_TESTS_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/statistical_tests_scipy.json")
add_executable(test_computation_truth_statistical_tests
    tests/computation_truth/test_computation_truth_statistical_tests.cpp
)
target_include_directories(test_computation_truth_statistical_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_statistical_tests PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_statistical_tests PRIVATE
    CYXWIZ_STATISTICAL_TESTS_FIXTURE="${CYXWIZ_STATISTICAL_TESTS_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_statistical_tests_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_statistical_tests>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_STATISTICAL_TESTS_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_statistical_tests>/computation_truth_fixtures/statistical_tests_scipy.json"
    SOURCES "${CYXWIZ_STATISTICAL_TESTS_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_statistical_tests copy_test_computation_truth_statistical_tests_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_statistical_tests PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_statistical_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: ROC / precision-recall curves against scikit-learn (TOFIX140 ROC / PR on the device) =====
set(CYXWIZ_ROC_PR_SKLEARN_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/roc_pr_sklearn.json"
)
add_executable(test_computation_truth_roc_pr
    tests/computation_truth/test_computation_truth_roc_pr.cpp
)
target_include_directories(test_computation_truth_roc_pr PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_roc_pr PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_roc_pr PRIVATE
    CYXWIZ_ROC_PR_FIXTURE="${CYXWIZ_ROC_PR_SKLEARN_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_roc_pr_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_roc_pr>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_ROC_PR_SKLEARN_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_roc_pr>/computation_truth_fixtures/roc_pr_sklearn.json"
    SOURCES "${CYXWIZ_ROC_PR_SKLEARN_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_roc_pr copy_test_computation_truth_roc_pr_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_roc_pr PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_roc_pr PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Clustering against PyTorch / scipy references (TOFIX140 clustering on the device) =====
set(CYXWIZ_CLUSTERING_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/clustering_pytorch.json"
)
set(CYXWIZ_TIME_SERIES_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/time_series_statsmodels.json")
add_executable(test_computation_truth_time_series
    tests/computation_truth/test_computation_truth_time_series.cpp
)
target_include_directories(test_computation_truth_time_series PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_time_series PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_time_series PRIVATE
    CYXWIZ_TIME_SERIES_FIXTURE="${CYXWIZ_TIME_SERIES_FIXTURE}"
)
set_target_properties(test_computation_truth_time_series PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Signal processing against numpy.fft / scipy.signal / PyWavelets (TOFIX129 D7).
set(CYXWIZ_SIGNAL_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/signal_scipy.json")
add_executable(test_computation_truth_signal
    tests/computation_truth/test_computation_truth_signal.cpp
)
target_include_directories(test_computation_truth_signal PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_signal PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_signal PRIVATE
    CYXWIZ_SIGNAL_FIXTURE="${CYXWIZ_SIGNAL_FIXTURE}"
)
set_target_properties(test_computation_truth_signal PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Tools > Utilities against hashlib, json, re, numpy and the exact unit
# definitions (TOFIX129 D12).
set(CYXWIZ_UTILITIES_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/utilities_truth.json")
add_executable(test_computation_truth_utilities
    tests/computation_truth/test_computation_truth_utilities.cpp
)
target_include_directories(test_computation_truth_utilities PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_utilities PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_utilities PRIVATE
    CYXWIZ_UTILITIES_FIXTURE="${CYXWIZ_UTILITIES_FIXTURE}"
)
set_target_properties(test_computation_truth_utilities PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Expressions, calculus, LP / QP and the optimizer paths against sympy / scipy /
# torch (TOFIX129 D10).
set(CYXWIZ_OPTIMIZATION_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/optimization_truth.json")
add_executable(test_computation_truth_optimization
    tests/computation_truth/test_computation_truth_optimization.cpp
)
target_include_directories(test_computation_truth_optimization PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_optimization PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_optimization PRIVATE
    CYXWIZ_OPTIMIZATION_FIXTURE="${CYXWIZ_OPTIMIZATION_FIXTURE}"
)
set_target_properties(test_computation_truth_optimization PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The word rule, stop words, Porter and VADER against Python / sklearn / NLTK /
# vaderSentiment (TOFIX129 D8).
set(CYXWIZ_TEXT_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/text_truth.json")
add_executable(test_computation_truth_text
    tests/computation_truth/test_computation_truth_text.cpp
)
target_include_directories(test_computation_truth_text PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_text PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_text PRIVATE
    CYXWIZ_TEXT_FIXTURE="${CYXWIZ_TEXT_FIXTURE}"
)
set_target_properties(test_computation_truth_text PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_computation_truth_clustering
    tests/computation_truth/test_computation_truth_clustering.cpp
)
target_include_directories(test_computation_truth_clustering PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_clustering PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_clustering PRIVATE
    CYXWIZ_CLUSTERING_FIXTURE="${CYXWIZ_CLUSTERING_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_clustering_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_clustering>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_CLUSTERING_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_clustering>/computation_truth_fixtures/clustering_pytorch.json"
    SOURCES "${CYXWIZ_CLUSTERING_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_clustering copy_test_computation_truth_clustering_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_clustering PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_clustering PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: classic ML against scikit-learn (TOFIX145 Group C, classic ML on the device) =====
set(CYXWIZ_CLASSIC_ML_SKLEARN_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/classic_ml_sklearn.json"
)
add_executable(test_computation_truth_classic_ml
    tests/computation_truth/test_computation_truth_classic_ml.cpp
    # Gradient Boosting with the objective numbers against GradientBoostingRegressor (TOFIX274 274.2b1)
    src/core/node_executors/gradient_boosting_trainer.cpp
    src/core/node_executors/gradient_tree_learner.cpp
    src/core/node_executors/gradient_boosting_model.cpp
    src/core/cox_model.cpp    # the trainer's time-to-event gradients
)
target_include_directories(test_computation_truth_classic_ml PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(test_computation_truth_classic_ml PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_classic_ml PRIVATE
    CYXWIZ_CLASSIC_ML_FIXTURE="${CYXWIZ_CLASSIC_ML_SKLEARN_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_classic_ml_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_classic_ml>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_CLASSIC_ML_SKLEARN_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_classic_ml>/computation_truth_fixtures/classic_ml_sklearn.json"
    SOURCES "${CYXWIZ_CLASSIC_ML_SKLEARN_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_classic_ml copy_test_computation_truth_classic_ml_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_classic_ml PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_classic_ml PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Word vector files and vocabulary alignment against gensim (TOFIX152).
set(CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures")
add_executable(test_computation_truth_word_embeddings
    tests/computation_truth/test_computation_truth_word_embeddings.cpp
)
target_include_directories(test_computation_truth_word_embeddings PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_word_embeddings PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_word_embeddings PRIVATE
    CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR="${CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR}"
)
add_custom_target(copy_test_computation_truth_word_embeddings_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_word_embeddings>/computation_truth_fixtures/word_embeddings"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR}/word_embeddings_gensim.json"
        "$<TARGET_FILE_DIR:test_computation_truth_word_embeddings>/computation_truth_fixtures/word_embeddings_gensim.json"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR}/word2vec_reference.json"
        "$<TARGET_FILE_DIR:test_computation_truth_word_embeddings>/computation_truth_fixtures/word2vec_reference.json"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR}/glove_reference.json"
        "$<TARGET_FILE_DIR:test_computation_truth_word_embeddings>/computation_truth_fixtures/glove_reference.json"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR}/fasttext_reference.json"
        "$<TARGET_FILE_DIR:test_computation_truth_word_embeddings>/computation_truth_fixtures/fasttext_reference.json"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR}/word_embeddings"
        "$<TARGET_FILE_DIR:test_computation_truth_word_embeddings>/computation_truth_fixtures/word_embeddings"
    SOURCES "${CYXWIZ_WORD_EMBEDDINGS_FIXTURE_DIR}/word_embeddings_gensim.json"
    VERBATIM
)
add_dependencies(test_computation_truth_word_embeddings copy_test_computation_truth_word_embeddings_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_word_embeddings PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_word_embeddings PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: PCA / t-SNE / UMAP against PyTorch / scipy references (TOFIX140 dimensionality reduction on the device) =====
set(CYXWIZ_DIMENSIONALITY_REDUCTION_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/dimensionality_reduction_pytorch.json"
)
add_executable(test_computation_truth_dimensionality_reduction
    tests/computation_truth/test_computation_truth_dimensionality_reduction.cpp
)
target_include_directories(test_computation_truth_dimensionality_reduction PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_computation_truth_dimensionality_reduction PRIVATE
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
target_compile_definitions(test_computation_truth_dimensionality_reduction PRIVATE
    CYXWIZ_DIMENSIONALITY_REDUCTION_FIXTURE="${CYXWIZ_DIMENSIONALITY_REDUCTION_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_computation_truth_dimensionality_reduction_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_dimensionality_reduction>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_DIMENSIONALITY_REDUCTION_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_dimensionality_reduction>/computation_truth_fixtures/dimensionality_reduction_pytorch.json"
    SOURCES "${CYXWIZ_DIMENSIONALITY_REDUCTION_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_dimensionality_reduction copy_test_computation_truth_dimensionality_reduction_fixture)
if(WIN32)
    target_compile_definitions(test_computation_truth_dimensionality_reduction PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_computation_truth_dimensionality_reduction PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: a CNN graph compiles, builds and runs (TOFIX140 A1) =====
add_executable(test_cnn_graph_training
    tests/test_cnn_graph_training.cpp
)
target_link_libraries(test_cnn_graph_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cnn_graph_training PRIVATE cyxwiz-training-core)

target_include_directories(test_cnn_graph_training PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cnn_graph_training PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cnn_graph_training PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
else()
endif()

set_target_properties(test_cnn_graph_training PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
# The residual CNN graph checked against PyTorch (TOFIX178 1.2).
target_compile_definitions(test_cnn_graph_training PRIVATE
    CYXWIZ_CNN_GRAPH_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cnn_graph_pytorch.json"
    CYXWIZ_WEIGHT_FILE_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/weight_files"
)

# ===== Test: weight files (PyTorch state-dict, safetensors) read without PyTorch (TOFIX178 1.9c) =====
add_executable(test_weight_file
    tests/test_weight_file.cpp
)
target_link_libraries(test_weight_file PRIVATE cyxwiz-training-core)
target_compile_features(test_weight_file PRIVATE cxx_std_20)
target_include_directories(test_weight_file PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_weight_file PRIVATE nlohmann_json::nlohmann_json)
set_target_properties(test_weight_file PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
target_compile_definitions(test_weight_file PRIVATE
    CYXWIZ_WEIGHT_FILE_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/weight_files"
)
add_test(NAME weight_file_contract COMMAND test_weight_file)

set(CYXWIZ_BRANCH_GRAPH_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/branch_graph_pytorch.json"
)
# ===== Test: branched graphs (Split) match PyTorch (TOFIX140 A2) =====
add_executable(test_branch_graph_training
    tests/test_branch_graph_training.cpp
    # Run Test on the graph model (TOFIX157)
)
target_link_libraries(test_branch_graph_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_branch_graph_training PRIVATE cyxwiz-training-core)
if(CYXWIZ_HAS_ONNX_EXPORT AND CYXWIZ_HAS_ONNX AND TARGET onnxruntime::onnxruntime)
    target_link_libraries(test_branch_graph_training PRIVATE onnxruntime::onnxruntime)
    target_compile_definitions(test_branch_graph_training PRIVATE CYXWIZ_TEST_ONNX_RUNTIME)
endif()

target_include_directories(test_branch_graph_training PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_branch_graph_training PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_branch_graph_training PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
        CYXWIZ_BRANCH_GRAPH_FIXTURE="${CYXWIZ_BRANCH_GRAPH_PYTORCH_FIXTURE}"
    )
else()
    target_compile_definitions(test_branch_graph_training PRIVATE
        CYXWIZ_BRANCH_GRAPH_FIXTURE="${CYXWIZ_BRANCH_GRAPH_PYTORCH_FIXTURE}"
    )
endif()

set_target_properties(test_branch_graph_training PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_custom_target(copy_test_branch_graph_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_branch_graph_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_BRANCH_GRAPH_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_branch_graph_training>/computation_truth_fixtures/branch_graph_pytorch.json"
    SOURCES "${CYXWIZ_BRANCH_GRAPH_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_branch_graph_training copy_test_branch_graph_training_fixture)

# ===== Test: Cross Attention graphs vs PyTorch (TOFIX140 Group C) =====
set(CYXWIZ_CROSS_ATTENTION_GRAPH_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/cross_attention_graph_pytorch.json"
)
add_executable(test_cross_attention_graph_training
    tests/test_cross_attention_graph_training.cpp
)
target_link_libraries(test_cross_attention_graph_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cross_attention_graph_training PRIVATE cyxwiz-training-core)

target_include_directories(test_cross_attention_graph_training PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cross_attention_graph_training PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cross_attention_graph_training PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
        CYXWIZ_CROSS_ATTENTION_GRAPH_FIXTURE="${CYXWIZ_CROSS_ATTENTION_GRAPH_PYTORCH_FIXTURE}"
    )
else()
    target_compile_definitions(test_cross_attention_graph_training PRIVATE
        CYXWIZ_CROSS_ATTENTION_GRAPH_FIXTURE="${CYXWIZ_CROSS_ATTENTION_GRAPH_PYTORCH_FIXTURE}"
    )
endif()

set_target_properties(test_cross_attention_graph_training PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_custom_target(copy_test_cross_attention_graph_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_cross_attention_graph_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_CROSS_ATTENTION_GRAPH_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_cross_attention_graph_training>/computation_truth_fixtures/cross_attention_graph_pytorch.json"
    SOURCES "${CYXWIZ_CROSS_ATTENTION_GRAPH_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_cross_attention_graph_training copy_test_cross_attention_graph_training_fixture)

# ===== Test: Linear Attention vs PyTorch (TOFIX140 Group C) =====
set(CYXWIZ_LINEAR_ATTENTION_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/linear_attention_pytorch.json"
)
add_executable(test_linear_attention_training
    tests/test_linear_attention_training.cpp
)
target_link_libraries(test_linear_attention_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_linear_attention_training PRIVATE cyxwiz-training-core)

target_include_directories(test_linear_attention_training PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_linear_attention_training PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_linear_attention_training PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
        CYXWIZ_LINEAR_ATTENTION_FIXTURE="${CYXWIZ_LINEAR_ATTENTION_PYTORCH_FIXTURE}"
    )
else()
    target_compile_definitions(test_linear_attention_training PRIVATE
        CYXWIZ_LINEAR_ATTENTION_FIXTURE="${CYXWIZ_LINEAR_ATTENTION_PYTORCH_FIXTURE}"
    )
endif()

set_target_properties(test_linear_attention_training PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_custom_target(copy_test_linear_attention_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_linear_attention_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_LINEAR_ATTENTION_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_linear_attention_training>/computation_truth_fixtures/linear_attention_pytorch.json"
    SOURCES "${CYXWIZ_LINEAR_ATTENTION_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_linear_attention_training copy_test_linear_attention_training_fixture)

set(CYXWIZ_CONV3D_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/conv3d_pytorch.json"
)
add_executable(test_conv3d_training
    tests/test_conv3d_training.cpp
)
target_link_libraries(test_conv3d_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_conv3d_training PRIVATE cyxwiz-training-core)

target_include_directories(test_conv3d_training PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_conv3d_training PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_conv3d_training PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
        CYXWIZ_CONV3D_FIXTURE="${CYXWIZ_CONV3D_PYTORCH_FIXTURE}"
    )
else()
    target_compile_definitions(test_conv3d_training PRIVATE
        CYXWIZ_CONV3D_FIXTURE="${CYXWIZ_CONV3D_PYTORCH_FIXTURE}"
    )
endif()

set_target_properties(test_conv3d_training PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_custom_target(copy_test_conv3d_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_conv3d_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_CONV3D_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_conv3d_training>/computation_truth_fixtures/conv3d_pytorch.json"
    SOURCES "${CYXWIZ_CONV3D_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_conv3d_training copy_test_conv3d_training_fixture)

set(CYXWIZ_IMAGE_TRANSFORMS_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/image_transforms_torchvision.json"
)
add_executable(test_image_transforms
    tests/test_image_transforms.cpp
)
target_link_libraries(test_image_transforms PRIVATE
    cyxwiz-backend
    nlohmann_json::nlohmann_json
)
target_compile_definitions(test_image_transforms PRIVATE
    CYXWIZ_IMAGE_TRANSFORMS_FIXTURE="${CYXWIZ_IMAGE_TRANSFORMS_FIXTURE}"
)
if(WIN32)
    target_compile_definitions(test_image_transforms PRIVATE NOMINMAX)
endif()
set_target_properties(test_image_transforms PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_custom_target(copy_test_image_transforms_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_image_transforms>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_IMAGE_TRANSFORMS_FIXTURE}"
        "$<TARGET_FILE_DIR:test_image_transforms>/computation_truth_fixtures/image_transforms_torchvision.json"
    SOURCES "${CYXWIZ_IMAGE_TRANSFORMS_FIXTURE}"
    VERBATIM
)
add_dependencies(test_image_transforms copy_test_image_transforms_fixture)

set(CYXWIZ_IMAGE_QUALITY_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/image_quality_opencv.json"
)
add_executable(test_image_quality
    tests/test_image_quality.cpp
)
target_link_libraries(test_image_quality PRIVATE
    cyxwiz-backend
    nlohmann_json::nlohmann_json
)
target_compile_definitions(test_image_quality PRIVATE
    CYXWIZ_IMAGE_QUALITY_FIXTURE="${CYXWIZ_IMAGE_QUALITY_FIXTURE}"
)
if(WIN32)
    target_compile_definitions(test_image_quality PRIVATE NOMINMAX)
endif()
set_target_properties(test_image_quality PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_custom_target(copy_test_image_quality_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_image_quality>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_IMAGE_QUALITY_FIXTURE}"
        "$<TARGET_FILE_DIR:test_image_quality>/computation_truth_fixtures/image_quality_opencv.json"
    SOURCES "${CYXWIZ_IMAGE_QUALITY_FIXTURE}"
    VERBATIM
)
add_dependencies(test_image_quality copy_test_image_quality_fixture)

# ===== Test: the OpenCV image steps (TOFIX178 1.3f) =====
add_executable(test_image_cv_steps tests/test_image_cv_steps.cpp)
target_link_libraries(test_image_cv_steps PRIVATE cyxwiz-image-cv)
if(WIN32)
    target_compile_definitions(test_image_cv_steps PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_image_cv_steps PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME image_cv_steps COMMAND test_image_cv_steps)

# ===== Test: prepared image set (TOFIX178 1.3a): images decoded once =====
add_executable(test_prepared_image_set
    tests/test_prepared_image_set.cpp
)
target_link_libraries(test_prepared_image_set PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_prepared_image_set PRIVATE cyxwiz-image-cv)
target_include_directories(test_prepared_image_set PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_prepared_image_set PRIVATE
    cyxwiz-training-core
    ${OpenCV_LIBS}
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_prepared_image_set PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_prepared_image_set PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_quality_opencv_parity COMMAND test_image_quality)

# ===== Test: the image index table (TOFIX178 1.3e) =====
add_executable(test_image_index
    tests/test_image_index.cpp
)
target_link_libraries(test_image_index PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_image_index PRIVATE cyxwiz-image-cv)
target_include_directories(test_image_index PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_image_index PRIVATE
    cyxwiz-training-core
    ${OpenCV_LIBS}
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_image_index PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_image_index PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_index COMMAND test_image_index)

# ===== Test: an image through the graph's image steps (TOFIX178 1.3e) =====
add_executable(test_image_pipeline_preview
    tests/test_image_pipeline_preview.cpp
)
target_link_libraries(test_image_pipeline_preview PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_image_pipeline_preview PRIVATE cyxwiz-image-cv)
target_include_directories(test_image_pipeline_preview PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_image_pipeline_preview PRIVATE
    cyxwiz-training-core
    ${OpenCV_LIBS}
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)
if(WIN32)
    target_compile_definitions(test_image_pipeline_preview PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_image_pipeline_preview PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_pipeline_preview COMMAND test_image_pipeline_preview)

# ===== Test: the image Profile's presentation (TOFIX178 1.3e) =====
add_executable(test_image_profile_presentation
    tests/test_image_profile_presentation.cpp
)
target_link_libraries(test_image_profile_presentation PRIVATE cyxwiz-engine-lib)
set_target_properties(test_image_profile_presentation PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_profile_presentation COMMAND test_image_profile_presentation)

# ===== Test: the image gallery's presentation (TOFIX178 1.3e) =====
add_executable(test_image_gallery_presentation
    tests/test_image_gallery_presentation.cpp
)
target_link_libraries(test_image_gallery_presentation PRIVATE cyxwiz-engine-lib)
set_target_properties(test_image_gallery_presentation PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_gallery_presentation COMMAND test_image_gallery_presentation)

# ===== Test: the page of a set's samples, whatever their type =====
add_executable(test_sample_gallery_presentation
    tests/test_sample_gallery_presentation.cpp
)
target_link_libraries(test_sample_gallery_presentation PRIVATE cyxwiz-engine-lib)
set_target_properties(test_sample_gallery_presentation PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME sample_gallery_presentation COMMAND test_sample_gallery_presentation)

# ===== Test: Data Studio > Prepare's image recipe (TOFIX178 1.6) =====
add_executable(test_image_recipe_presentation
    tests/test_image_recipe_presentation.cpp
)
target_link_libraries(test_image_recipe_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_image_recipe_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_image_recipe_presentation PRIVATE cyxwiz-image-cv cyxwiz-backend nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_image_recipe_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_image_recipe_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_recipe_presentation COMMAND test_image_recipe_presentation)

# ===== Test: Explore > Images viewer: zoom, orientation, pixels, histograms =====
add_executable(test_image_viewer
    tests/test_image_viewer.cpp
)
target_link_libraries(test_image_viewer PRIVATE cyxwiz-engine-lib)
target_include_directories(test_image_viewer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_image_viewer PRIVATE ${OpenCV_LIBS})
set_target_properties(test_image_viewer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_viewer COMMAND test_image_viewer)

# ===== Test: scheduler nodes vs PyTorch (TOFIX140 A3) =====
set(CYXWIZ_SCHEDULER_NODE_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/scheduler_node_pytorch.json")
add_executable(test_scheduler_node_training
    tests/test_scheduler_node_training.cpp
)
configure_training_executor_harness(test_scheduler_node_training)
target_compile_definitions(test_scheduler_node_training PRIVATE
    CYXWIZ_SCHEDULER_NODE_FIXTURE="${CYXWIZ_SCHEDULER_NODE_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_scheduler_node_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_scheduler_node_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_SCHEDULER_NODE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_scheduler_node_training>/computation_truth_fixtures/scheduler_node_pytorch.json"
    SOURCES "${CYXWIZ_SCHEDULER_NODE_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_scheduler_node_training copy_test_scheduler_node_training_fixture)

# ===== Test: one group-training round vs PyTorch (TOFIX166) =====
add_executable(test_round_training_session
    tests/test_round_training_session.cpp
)
configure_training_executor_harness(test_round_training_session)
target_compile_definitions(test_round_training_session PRIVATE
    CYXWIZ_ROUND_TRAINING_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/round_training_pytorch.json"
    CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
)
add_test(NAME round_training_pytorch_parity COMMAND test_round_training_session)

# ===== Test: the learning rate range test vs PyTorch (TOFIX129 D11) =====
set(CYXWIZ_LEARNING_RATE_RANGE_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/learning_rate_range_pytorch.json")
add_executable(test_learning_rate_range
    tests/test_learning_rate_range.cpp
)
configure_training_executor_harness(test_learning_rate_range)
target_compile_definitions(test_learning_rate_range PRIVATE
    CYXWIZ_LEARNING_RATE_RANGE_FIXTURE="${CYXWIZ_LEARNING_RATE_RANGE_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_learning_rate_range_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_learning_rate_range>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_LEARNING_RATE_RANGE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_learning_rate_range>/computation_truth_fixtures/learning_rate_range_pytorch.json"
    SOURCES "${CYXWIZ_LEARNING_RATE_RANGE_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_learning_rate_range copy_test_learning_rate_range_fixture)
add_test(NAME learning_rate_range_pytorch_parity COMMAND test_learning_rate_range)

# ===== Test: training health statistics vs numpy / PyTorch (TOFIX129 D11) =====
add_executable(test_training_health
    tests/test_training_health.cpp
    src/core/training_health_presentation.cpp
    src/core/compiled_node_presentation.cpp
)
configure_training_executor_harness(test_training_health)
target_compile_definitions(test_training_health PRIVATE
    CYXWIZ_TRAINING_HEALTH_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/training_health_pytorch.json"
)
add_test(NAME training_health_parity COMMAND test_training_health)

# ===== Test: regularization nodes vs PyTorch (TOFIX140 A4) =====
set(CYXWIZ_REGULARIZATION_NODE_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/regularization_node_pytorch.json")
add_executable(test_regularization_node_training
    tests/test_regularization_node_training.cpp
)
configure_training_executor_harness(test_regularization_node_training)
target_compile_definitions(test_regularization_node_training PRIVATE
    CYXWIZ_REGULARIZATION_NODE_FIXTURE="${CYXWIZ_REGULARIZATION_NODE_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_regularization_node_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_regularization_node_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_REGULARIZATION_NODE_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_regularization_node_training>/computation_truth_fixtures/regularization_node_pytorch.json"
    SOURCES "${CYXWIZ_REGULARIZATION_NODE_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_regularization_node_training copy_test_regularization_node_training_fixture)

# ===== Test: PPO math (cyxwiz/rl/ppo.h) vs PyTorch / Stable-Baselines3 (TOFIX195 S4.1) =====
set(CYXWIZ_PPO_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/ppo_pytorch.json")
add_executable(test_computation_truth_ppo tests/test_computation_truth_ppo.cpp)
target_link_libraries(test_computation_truth_ppo PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json)
target_include_directories(test_computation_truth_ppo PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_computation_truth_ppo PRIVATE CYXWIZ_PPO_FIXTURE="${CYXWIZ_PPO_PYTORCH_FIXTURE}" NOMINMAX)
add_custom_target(copy_test_computation_truth_ppo_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_ppo>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_PPO_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_ppo>/computation_truth_fixtures/ppo_pytorch.json"
    SOURCES "${CYXWIZ_PPO_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_ppo copy_test_computation_truth_ppo_fixture)

# ===== Test: SAC math (cyxwiz/rl/sac.h) vs PyTorch / Stable-Baselines3 (TOFIX216 S2) =====
set(CYXWIZ_SAC_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sac_pytorch.json")
add_executable(test_computation_truth_sac tests/test_computation_truth_sac.cpp)
target_link_libraries(test_computation_truth_sac PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json)
target_include_directories(test_computation_truth_sac PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_computation_truth_sac PRIVATE CYXWIZ_SAC_FIXTURE="${CYXWIZ_SAC_PYTORCH_FIXTURE}" NOMINMAX)
add_custom_target(copy_test_computation_truth_sac_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_sac>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_SAC_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_sac>/computation_truth_fixtures/sac_pytorch.json"
    SOURCES "${CYXWIZ_SAC_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_sac copy_test_computation_truth_sac_fixture)
add_test(NAME sac_pytorch_parity COMMAND test_computation_truth_sac)

# ===== Test: TD3 math (cyxwiz/rl/td3.h) vs PyTorch / Stable-Baselines3 (TOFIX216 TD3 U2) =====
set(CYXWIZ_TD3_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/td3_pytorch.json")
add_executable(test_computation_truth_td3 tests/test_computation_truth_td3.cpp)
target_link_libraries(test_computation_truth_td3 PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json)
target_include_directories(test_computation_truth_td3 PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_computation_truth_td3 PRIVATE CYXWIZ_TD3_FIXTURE="${CYXWIZ_TD3_PYTORCH_FIXTURE}" NOMINMAX)
add_custom_target(copy_test_computation_truth_td3_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_td3>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_TD3_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_td3>/computation_truth_fixtures/td3_pytorch.json"
    SOURCES "${CYXWIZ_TD3_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_td3 copy_test_computation_truth_td3_fixture)
add_test(NAME td3_pytorch_parity COMMAND test_computation_truth_td3)

# ===== Test: DQN math (cyxwiz/rl/dqn.h) vs PyTorch / Stable-Baselines3 (TOFIX216 DQN V2) =====
set(CYXWIZ_DQN_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/dqn_pytorch.json")
add_executable(test_computation_truth_dqn tests/test_computation_truth_dqn.cpp)
target_link_libraries(test_computation_truth_dqn PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json)
target_include_directories(test_computation_truth_dqn PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_computation_truth_dqn PRIVATE CYXWIZ_DQN_FIXTURE="${CYXWIZ_DQN_PYTORCH_FIXTURE}" NOMINMAX)
add_custom_target(copy_test_computation_truth_dqn_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_dqn>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_DQN_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_dqn>/computation_truth_fixtures/dqn_pytorch.json"
    SOURCES "${CYXWIZ_DQN_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_dqn copy_test_computation_truth_dqn_fixture)
add_test(NAME dqn_pytorch_parity COMMAND test_computation_truth_dqn)

# ===== Test: gradient clipping (host, device, fused Adam) vs torch clip_grad_norm_ + Adam (TOFIX206) =====
set(CYXWIZ_GRADIENT_CLIPPING_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/gradient_clipping_pytorch.json")
add_executable(test_computation_truth_gradient_clipping tests/test_computation_truth_gradient_clipping.cpp)
target_link_libraries(test_computation_truth_gradient_clipping PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json)
target_include_directories(test_computation_truth_gradient_clipping PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_computation_truth_gradient_clipping PRIVATE
    CYXWIZ_GRADIENT_CLIPPING_FIXTURE="${CYXWIZ_GRADIENT_CLIPPING_PYTORCH_FIXTURE}" NOMINMAX)
add_custom_target(copy_test_computation_truth_gradient_clipping_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_computation_truth_gradient_clipping>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_GRADIENT_CLIPPING_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_computation_truth_gradient_clipping>/computation_truth_fixtures/gradient_clipping_pytorch.json"
    SOURCES "${CYXWIZ_GRADIENT_CLIPPING_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_computation_truth_gradient_clipping copy_test_computation_truth_gradient_clipping_fixture)

# ===== Test: 50-step optimizer trajectories in which epsilon matters, vs PyTorch (TOFIX228 1.4, ORA-03) =====
set(CYXWIZ_OPTIMIZER_TRAJECTORY_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/optimizer_trajectory_pytorch.json")
add_executable(test_computation_truth_optimizer_trajectory
    tests/computation_truth/test_computation_truth_optimizer_trajectory.cpp)
target_link_libraries(test_computation_truth_optimizer_trajectory PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json)
target_include_directories(test_computation_truth_optimizer_trajectory PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_computation_truth_optimizer_trajectory PRIVATE
    CYXWIZ_OPTIMIZER_TRAJECTORY_FIXTURE="${CYXWIZ_OPTIMIZER_TRAJECTORY_PYTORCH_FIXTURE}" NOMINMAX)
set_target_properties(test_computation_truth_optimizer_trajectory PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: BatchNorm 1D over several training batches, vs PyTorch (TOFIX228 1.4) =====
add_executable(test_computation_truth_batchnorm1d tests/computation_truth/test_computation_truth_batchnorm1d.cpp)
target_link_libraries(test_computation_truth_batchnorm1d PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json)
target_include_directories(test_computation_truth_batchnorm1d PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_computation_truth_batchnorm1d PRIVATE
    CYXWIZ_BATCHNORM1D_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/batchnorm1d_pytorch.json"
    NOMINMAX)
set_target_properties(test_computation_truth_batchnorm1d PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")


# ===== Test: validation passes keep their time over a long run (state carried across steps is evaluated) =====
add_executable(test_carried_state_long_run
    tests/test_carried_state_long_run.cpp
    src/core/training_health.cpp
)
target_link_libraries(test_carried_state_long_run PRIVATE cyxwiz-backend)
target_include_directories(test_carried_state_long_run PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_carried_state_long_run PRIVATE NOMINMAX)
set_target_properties(test_carried_state_long_run PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME carried_state_long_run COMMAND test_carried_state_long_run)
set_tests_properties(carried_state_long_run PROPERTIES ENVIRONMENT "CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu")

# ===== Test: observation/reward normalisation vs Stable-Baselines3's VecNormalize (TOFIX195 S4.3a) =====
add_executable(test_computation_truth_vec_normalize
    tests/test_computation_truth_vec_normalize.cpp
)
target_link_libraries(test_computation_truth_vec_normalize PRIVATE cyxwiz-training-core)
target_link_libraries(test_computation_truth_vec_normalize PRIVATE nlohmann_json::nlohmann_json)
target_compile_definitions(test_computation_truth_vec_normalize PRIVATE
    CYXWIZ_VEC_NORMALIZE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/vec_normalize_sb3.json")

# ===== Test: an episode's reward terms and endings, summed as the trainers sum the return (TOFIX257 A2) =====
add_executable(test_rl_episode_terms
    tests/test_rl_episode_terms.cpp
)
target_link_libraries(test_rl_episode_terms PRIVATE cyxwiz-training-core)
target_include_directories(test_rl_episode_terms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME rl_episode_terms COMMAND test_rl_episode_terms)

# ===== Test: a task's Python terms in the environment's steps, with a scripted evaluator (TOFIX258 S2) =====
add_executable(test_rl_engine_terms
    tests/test_rl_engine_terms.cpp
)
target_link_libraries(test_rl_engine_terms PRIVATE cyxwiz-plugin-host cyxwiz-backend imgui::imgui spdlog::spdlog)
target_include_directories(test_rl_engine_terms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME rl_engine_terms COMMAND test_rl_engine_terms)

# ===== Test: an environment held against its contract before a training, on scripted environments =====
add_executable(test_rl_task_check
    tests/test_rl_task_check.cpp
)
target_link_libraries(test_rl_task_check PRIVATE cyxwiz-plugin-host cyxwiz-backend imgui::imgui spdlog::spdlog)
target_include_directories(test_rl_task_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME rl_task_check COMMAND test_rl_task_check)

# Policies and baselines on chosen conditions, each on the same starts
add_executable(test_rl_policy_evaluation
    tests/test_rl_policy_evaluation.cpp
)
target_link_libraries(test_rl_policy_evaluation PRIVATE cyxwiz-rl-run)
add_test(NAME rl_policy_evaluation COMMAND test_rl_policy_evaluation)

add_executable(test_rl_evaluate_presentation
    tests/test_rl_evaluate_presentation.cpp
)
target_link_libraries(test_rl_evaluate_presentation PRIVATE cyxwiz-rl-run)
add_test(NAME rl_evaluate_presentation COMMAND test_rl_evaluate_presentation)

add_executable(test_rl_task_document
    tests/test_rl_task_document.cpp
)
target_link_libraries(test_rl_task_document PRIVATE cyxwiz-training-core)
target_include_directories(test_rl_task_document PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME rl_task_document COMMAND test_rl_task_document)

# ===== Test: what the task nodes and their Properties say (TOFIX257) =====
add_executable(test_rl_task_presentation
    tests/test_rl_task_presentation.cpp
)
target_link_libraries(test_rl_task_presentation PRIVATE cyxwiz-training-core)
target_include_directories(test_rl_task_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME rl_task_presentation COMMAND test_rl_task_presentation)

# ===== Test: the PPO trainer learns CartPole (and InvertedPendulum with the MuJoCo plugin) (TOFIX195 S4.2) =====
add_executable(test_ppo_trainer
    tests/test_ppo_trainer.cpp
)
target_link_libraries(test_ppo_trainer PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_ppo_trainer PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui)
target_include_directories(test_ppo_trainer PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
if(WIN32)
    target_compile_definitions(test_ppo_trainer PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME ppo_trainer_cartpole COMMAND test_ppo_trainer)

# ===== Test: a run that stopped goes on where it was: PPO, SAC, TD3 and DQN, bit for bit (TOFIX262 RL-3) =====
add_executable(test_rl_run_progress
    tests/test_rl_run_progress.cpp
)
target_link_libraries(test_rl_run_progress PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_rl_run_progress PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui)
target_include_directories(test_rl_run_progress PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
if(WIN32)
    target_compile_definitions(test_rl_run_progress PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME rl_run_progress COMMAND test_rl_run_progress)

# ===== Test: a run's checkpoints: its plan compared, its progress and replay buffer written and read back,
# a broken or half-written folder refused, the writer thread (TOFIX262 RL-3) =====
add_executable(test_rl_checkpoint
    tests/test_rl_checkpoint.cpp
)
target_link_libraries(test_rl_checkpoint PRIVATE cyxwiz-rl-run)
target_include_directories(test_rl_checkpoint PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
if(WIN32)
    target_compile_definitions(test_rl_checkpoint PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME rl_checkpoint COMMAND test_rl_checkpoint)

# ===== Test: what a training run keeps of itself: PPO, SAC, TD3 and DQN stopped and gone on from their
# checkpoint folder, when checkpoints are written, what is refused, the best policy kept and compared
# with the last one (TOFIX262 RL-3) =====
add_executable(test_rl_run_keeping
    tests/test_rl_run_keeping.cpp
)
target_link_libraries(test_rl_run_keeping PRIVATE cyxwiz-rl-run)
add_test(NAME rl_run_keeping COMMAND test_rl_run_keeping)

# ===== Test: what the screens say about what a run keeps of itself: the dashboard's saved line, the best
# policy against the last one, the card of a run that was cut off, the RL rows of Resume a run (TOFIX262 RL-3) =====
add_executable(test_rl_keeping_presentation
    tests/test_rl_keeping_presentation.cpp
)
target_link_libraries(test_rl_keeping_presentation PRIVATE cyxwiz-rl-run)
add_test(NAME rl_keeping_presentation COMMAND test_rl_keeping_presentation)

# ===== Test: the SAC trainer: replay buffer, three SB3 gradient steps, a small task (TOFIX216 S3) =====
set(CYXWIZ_SAC_STEP_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sac_step_sb3.json")
add_executable(test_sac_trainer
    tests/test_sac_trainer.cpp
)
target_link_libraries(test_sac_trainer PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_sac_trainer PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui nlohmann_json::nlohmann_json)
target_include_directories(test_sac_trainer PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_sac_trainer PRIVATE CYXWIZ_SAC_STEP_FIXTURE="${CYXWIZ_SAC_STEP_FIXTURE}")
if(WIN32)
    target_compile_definitions(test_sac_trainer PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_custom_target(copy_test_sac_trainer_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_sac_trainer>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_SAC_STEP_FIXTURE}"
        "$<TARGET_FILE_DIR:test_sac_trainer>/computation_truth_fixtures/sac_step_sb3.json"
    SOURCES "${CYXWIZ_SAC_STEP_FIXTURE}"
    VERBATIM
)
add_dependencies(test_sac_trainer copy_test_sac_trainer_fixture)
add_test(NAME sac_trainer COMMAND test_sac_trainer)

# ===== Test: the TD3 trainer: four SB3 gradient steps, a small task (TOFIX216 TD3 U3) =====
set(CYXWIZ_TD3_STEP_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/td3_step_sb3.json")
add_executable(test_td3_trainer
    tests/test_td3_trainer.cpp
)
target_link_libraries(test_td3_trainer PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_td3_trainer PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui nlohmann_json::nlohmann_json)
target_include_directories(test_td3_trainer PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_td3_trainer PRIVATE CYXWIZ_TD3_STEP_FIXTURE="${CYXWIZ_TD3_STEP_FIXTURE}")
if(WIN32)
    target_compile_definitions(test_td3_trainer PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_custom_target(copy_test_td3_trainer_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_td3_trainer>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_TD3_STEP_FIXTURE}"
        "$<TARGET_FILE_DIR:test_td3_trainer>/computation_truth_fixtures/td3_step_sb3.json"
    SOURCES "${CYXWIZ_TD3_STEP_FIXTURE}"
    VERBATIM
)
add_dependencies(test_td3_trainer copy_test_td3_trainer_fixture)
add_test(NAME td3_trainer COMMAND test_td3_trainer)

# ===== Test: the DQN trainer: four SB3 gradient steps, two target updates, a small task (TOFIX216 DQN V3) =====
set(CYXWIZ_DQN_STEP_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/dqn_step_sb3.json")
add_executable(test_dqn_trainer
    tests/test_dqn_trainer.cpp
)
target_link_libraries(test_dqn_trainer PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_dqn_trainer PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui nlohmann_json::nlohmann_json)
target_include_directories(test_dqn_trainer PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_compile_definitions(test_dqn_trainer PRIVATE CYXWIZ_DQN_STEP_FIXTURE="${CYXWIZ_DQN_STEP_FIXTURE}")
if(WIN32)
    target_compile_definitions(test_dqn_trainer PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_custom_target(copy_test_dqn_trainer_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_dqn_trainer>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_DQN_STEP_FIXTURE}"
        "$<TARGET_FILE_DIR:test_dqn_trainer>/computation_truth_fixtures/dqn_step_sb3.json"
    SOURCES "${CYXWIZ_DQN_STEP_FIXTURE}"
    VERBATIM
)
add_dependencies(test_dqn_trainer copy_test_dqn_trainer_fixture)
add_test(NAME dqn_trainer COMMAND test_dqn_trainer)

# ===== Test: RL graphs compile (Environment, layers, heads, PPO) and say what is wrong (TOFIX195 S4.3) =====
add_executable(test_rl_graph_compile tests/test_rl_graph_compile.cpp)
target_link_libraries(test_rl_graph_compile PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_rl_graph_compile PRIVATE cyxwiz-training-core)
target_compile_definitions(test_rl_graph_compile PRIVATE
    CYXWIZ_PPO_REFERENCE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/resources/rl_reference/ppo_sb3_curves.json"
    CYXWIZ_SAC_REFERENCE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/resources/rl_reference/sac_sb3_curves.json"
    CYXWIZ_TD3_REFERENCE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/resources/rl_reference/td3_sb3_curves.json"
    CYXWIZ_DQN_REFERENCE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/resources/rl_reference/dqn_sb3_curves.json"
    CYXWIZ_RL_EXAMPLES_DIR="${CMAKE_SOURCE_DIR}/examples/cyxgraph/rl")
if(MSVC)
    target_link_options(test_rl_graph_compile PRIVATE /STACK:4194304)
endif()
add_test(NAME rl_graph_compile COMMAND test_rl_graph_compile)

# ===== Test: Train on an RL graph: the PPO pattern learns CartPole through RLTrainingRun (TOFIX195 S4.3) =====
add_executable(test_rl_graph_training
    tests/test_rl_graph_training.cpp
)
target_link_libraries(test_rl_graph_training PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_rl_graph_training PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui)
target_include_directories(test_rl_graph_training PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
if(WIN32)
    target_compile_definitions(test_rl_graph_training PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
if(MSVC)
    target_link_options(test_rl_graph_training PRIVATE /STACK:4194304)
endif()
add_test(NAME rl_graph_training_cartpole COMMAND test_rl_graph_training)

# ===== Tool: the RL stability gate's runs, one task and seed per process (TOFIX195) =====
# Not a ctest: HalfCheetah trains for a million steps.
add_executable(cyxwiz-rl-stability-gate
    tests/tool_rl_stability_gate.cpp
)
target_link_libraries(cyxwiz-rl-stability-gate PRIVATE cyxwiz-engine-lib)
target_link_libraries(cyxwiz-rl-stability-gate PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui)
target_include_directories(cyxwiz-rl-stability-gate PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
if(WIN32)
    target_compile_definitions(cyxwiz-rl-stability-gate PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
if(MSVC)
    target_link_options(cyxwiz-rl-stability-gate PRIVATE /STACK:4194304)
endif()
# The gate's protocol does not drift: what the tool would run for every task
# and learner (it prints it and trains nothing, so no GPU is needed) against
# the stored copy. The MuJoCo tasks are checked when the plugin is built.
if(Python3_EXECUTABLE)
    set(_cyxwiz_rl_gate_plugin_args)
    if(CYXWIZ_BUILD_MUJOCO_PLUGIN)
        set(_cyxwiz_rl_gate_plugin_args --plugin-dir "${CMAKE_SOURCE_DIR}/plugins/simulation/mujoco")
    endif()
    add_test(NAME rl_gate_configs
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_rl_gate_configs.py"
                "$<TARGET_FILE:cyxwiz-rl-stability-gate>"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/rl_gate_configs.json"
                ${_cyxwiz_rl_gate_plugin_args})
    # The PPO gate's judge keeps its rule (rate + median reach; a seed outside
    # SB3's range is reported, not failing; TOFIX221). Python only, no build.
    add_test(NAME rl_stability_gate_judge
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_judge_rl_stability_gate.py")
endif()

# ===== Test: what the RL surfaces say about a PPO run's device (TOFIX206) =====
add_executable(test_rl_device_presentation
    tests/test_rl_device_presentation.cpp
)
target_link_libraries(test_rl_device_presentation PRIVATE cyxwiz-engine-lib)
if(WIN32)
    target_compile_definitions(test_rl_device_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME rl_device_presentation COMMAND test_rl_device_presentation)

# ===== Test: what the Background Tasks window says (TOFIX129 C6) =====
add_executable(test_task_list_presentation
    tests/test_task_list_presentation.cpp
    src/core/task_list_presentation.cpp
    src/core/rl_device_presentation.cpp
)
if(WIN32)
    target_compile_definitions(test_task_list_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME task_list_presentation COMMAND test_task_list_presentation)

# ===== Test: the built-in tutorials and their step card (TOFIX129 C6) =====
add_executable(test_tutorial_content
    tests/test_tutorial_content.cpp
    src/core/tutorial_content.cpp
)
if(WIN32)
    target_compile_definitions(test_tutorial_content PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME tutorial_content COMMAND test_tutorial_content)

# ===== Test: the Policy Playback panel's words (TOFIX195 S5.3) =====
add_executable(test_rl_playback_presentation
    tests/test_rl_playback_presentation.cpp
)
target_link_libraries(test_rl_playback_presentation PRIVATE cyxwiz-engine-lib)
if(WIN32)
    target_compile_definitions(test_rl_playback_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME rl_playback_presentation COMMAND test_rl_playback_presentation)

# ===== Test: what the RL Training Dashboard says (TOFIX129 B4-8) =====
add_executable(test_rl_dashboard_presentation
    tests/test_rl_dashboard_presentation.cpp
)
target_link_libraries(test_rl_dashboard_presentation PRIVATE cyxwiz-engine-lib)
if(WIN32)
    target_compile_definitions(test_rl_dashboard_presentation PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME rl_dashboard_presentation COMMAND test_rl_dashboard_presentation)

# ===== Test: the Python SDK tab's scripts (TOFIX273 4n) =====
add_executable(test_rl_python_presentation tests/test_rl_python_presentation.cpp)
target_link_libraries(test_rl_python_presentation PRIVATE cyxwiz-training-core)
add_test(NAME rl_python_presentation COMMAND test_rl_python_presentation)

# ===== Test: reopening the last project (TOFIX129 B9-3) =====
add_executable(test_project_session
    tests/test_project_session.cpp
)
target_link_libraries(test_project_session PRIVATE cyxwiz-engine-lib)
if(WIN32)
    target_compile_definitions(test_project_session PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME project_session COMMAND test_project_session)

# ===== Test: packages for new project environments (TOFIX129 B9-9) =====
add_executable(test_python_package_list
    tests/test_python_package_list.cpp
)
target_link_libraries(test_python_package_list PRIVATE cyxwiz-engine-lib)
if(WIN32)
    target_compile_definitions(test_python_package_list PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME python_package_list COMMAND test_python_package_list)

# ===== Test: text as the interface draws it (Arabic forms, right to left) =====
add_executable(test_display_text
    tests/test_display_text.cpp
)
target_link_libraries(test_display_text PRIVATE cyxwiz-engine-lib)
if(WIN32)
    target_compile_definitions(test_display_text PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME display_text COMMAND test_display_text)

# ===== Test: metric learning (pairs, triplets) vs PyTorch (TOFIX140 A5) =====
set(CYXWIZ_METRIC_GRAPH_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/metric_graph_pytorch.json")
add_executable(test_metric_graph_training
    tests/test_metric_graph_training.cpp
)
target_link_libraries(test_metric_graph_training PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_metric_graph_training)
target_compile_definitions(test_metric_graph_training PRIVATE
    CYXWIZ_METRIC_GRAPH_FIXTURE="${CYXWIZ_METRIC_GRAPH_PYTORCH_FIXTURE}"
)
add_custom_target(copy_test_metric_graph_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_metric_graph_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_METRIC_GRAPH_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_metric_graph_training>/computation_truth_fixtures/metric_graph_pytorch.json"
    SOURCES "${CYXWIZ_METRIC_GRAPH_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_metric_graph_training copy_test_metric_graph_training_fixture)

# ===== Test: Conv1D graphs vs PyTorch (TOFIX140) =====
set(CYXWIZ_CONV1D_GRAPH_PYTORCH_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/conv1d_graph_pytorch.json")
# A recurrent layer first on time-series window rows (TOFIX223 0.20).
add_executable(test_time_series_recurrent_rows tests/test_time_series_recurrent_rows.cpp)
configure_training_executor_harness(test_time_series_recurrent_rows)
target_include_directories(test_time_series_recurrent_rows PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
add_test(NAME time_series_recurrent_rows COMMAND test_time_series_recurrent_rows)

add_executable(test_conv1d_graph_training
    tests/test_conv1d_graph_training.cpp
)
target_link_libraries(test_conv1d_graph_training PRIVATE cyxwiz-engine-lib)  # compiled_node_presentation
configure_training_executor_harness(test_conv1d_graph_training)
target_compile_definitions(test_conv1d_graph_training PRIVATE
    CYXWIZ_CONV1D_GRAPH_FIXTURE="${CYXWIZ_CONV1D_GRAPH_PYTORCH_FIXTURE}"
    CYXWIZ_WEIGHT_FILE_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/weight_files"
)
add_custom_target(copy_test_conv1d_graph_training_fixture
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_conv1d_graph_training>/computation_truth_fixtures"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CYXWIZ_CONV1D_GRAPH_PYTORCH_FIXTURE}"
        "$<TARGET_FILE_DIR:test_conv1d_graph_training>/computation_truth_fixtures/conv1d_graph_pytorch.json"
    SOURCES "${CYXWIZ_CONV1D_GRAPH_PYTORCH_FIXTURE}"
    VERBATIM
)
add_dependencies(test_conv1d_graph_training copy_test_conv1d_graph_training_fixture)

# ===== Oracle level 2: a model trained a few steps against PyTorch running
# the Engine's own export of the graph (TOFIX228 1.5b). Fixtures and the
# committed exports: tests/computation_truth/fixtures/train_trajectory/.
add_executable(test_oracle_train
    tests/oracle/test_oracle_train.cpp
)
configure_training_executor_harness(test_oracle_train)

# One ignore_index for token tagging (TOFIX242 2.4f): an NER Sequence Builder's
# value beside the loss's pads with the loss's, trains as a -100 / -100 run.
add_executable(test_sequence_ignore_index
    tests/test_sequence_ignore_index.cpp
)
configure_training_executor_harness(test_sequence_ignore_index)

# One batch type for every kind of data (TOFIX242 2.5a): the token batchers
# are IBatchers; word + POS fusion batches come packed; the trajectories are
# printed exactly (the merge changed no maths).
add_executable(test_one_batch_type
    tests/test_one_batch_type.cpp
)
configure_training_executor_harness(test_one_batch_type)

# ===== Oracle level 3: tabular data end to end against Python (TOFIX228 1.6):
# CSV -> Data Input -> StandardScaler with the training split -> the Arrow
# batchers -> TrainingExecutor. Fixtures: tests/computation_truth/fixtures/
# data_parity/ and data_parity_tabular_pytorch.json.
add_executable(test_oracle_data
    tests/oracle/test_oracle_data.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_oracle_data PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_oracle_data)
target_link_libraries(test_oracle_data PRIVATE duckdb cyxwiz-image-cv ${OpenCV_LIBS})

# ===== Oracle: the split with rows kept together (TOFIX251 251.11) =====
# AssignGroupedSplitPartitions / SplitSamples with groups against its Python
# port (fixtures/grouped_split_reference.json,
# reference/generate_grouped_split_fixtures.py); whole classes in one part,
# the same for samples, tables and Parquet files (251.21e). Host only.
add_executable(test_grouped_split
    tests/test_grouped_split.cpp
)
target_link_libraries(test_grouped_split PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_grouped_split)

# ===== Oracle: a resumed run is the run never stopped (TOFIX242 2.6g) =====
# Every kind of data the executor trains, resumed at every epoch end and
# inside an epoch, against its own straight run; the optimizer and scheduler
# state after a resume against PyTorch's load_state_dict
# (fixtures/resume_pytorch.json, reference/generate_resume_fixtures.py).
add_executable(test_oracle_resume
    tests/oracle/test_oracle_resume.cpp
    tests/support/stb_image_impl.cpp
)
target_link_libraries(test_oracle_resume PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_oracle_resume)
target_link_libraries(test_oracle_resume PRIVATE duckdb cyxwiz-image-cv ${OpenCV_LIBS})

# ===== Oracle: the audio DSP core against torchaudio (TOFIX251 251.1, 251.2, 251.9) =====
# cyxwiz/audio_dsp.h (STFT, mel filterbank, dB / log, MFCC, resampling, the
# training augmentations) and the SDK wrapper's mel path and resampling,
# fixtures/audio_dsp_torchaudio.json, audio_resample_torchaudio.json,
# audio_augment_torchaudio.json and audio_deltas_torchaudio.json
# (reference/generate_audio_dsp_fixtures.py, run from the oracle venv).
add_executable(test_oracle_audio_dsp
    tests/oracle/test_oracle_audio_dsp.cpp
)
target_include_directories(test_oracle_audio_dsp PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_dsp PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_dsp PRIVATE
    CYXWIZ_AUDIO_DSP_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_dsp_torchaudio.json"
    CYXWIZ_AUDIO_RESAMPLE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_resample_torchaudio.json"
    CYXWIZ_AUDIO_AUGMENT_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_augment_torchaudio.json"
    CYXWIZ_AUDIO_DELTAS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_deltas_torchaudio.json")
set_target_properties(test_oracle_audio_dsp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: a mel spectrogram back into sound against torchaudio (TOFIX251 251.17) =====
# cyxwiz/audio_dsp.h (InverseStft, UnscaleFeatures, InverseMelScale, GriffinLim,
# MelToAudio) and WAV files written by AudioProcessing, against
# fixtures/audio_synthesis_torchaudio.json
# (reference/generate_audio_synthesis_fixtures.py, run from the oracle venv).
add_executable(test_oracle_audio_synthesis
    tests/oracle/test_oracle_audio_synthesis.cpp
)
target_include_directories(test_oracle_audio_synthesis PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_synthesis PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_synthesis PRIVATE
    CYXWIZ_AUDIO_SYNTHESIS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_synthesis_torchaudio.json")
set_target_properties(test_oracle_audio_synthesis PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: rooms and recorded noise against torchaudio (TOFIX251 251.21a) =====
# cyxwiz/audio_dsp.h (Convolve, AddRoomEcho, MakeRoomResponses, RecordingPieces),
# fixtures/audio_room_torchaudio.json (reference/generate_audio_room_fixtures.py,
# run from the oracle venv).
add_executable(test_oracle_audio_room
    tests/oracle/test_oracle_audio_room.cpp
)
target_include_directories(test_oracle_audio_room PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_room PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_room PRIVATE
    CYXWIZ_AUDIO_ROOM_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_room_torchaudio.json")
set_target_properties(test_oracle_audio_room PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: Kaldi's filterbank features against torchaudio (TOFIX251 251.21c) =====
# cyxwiz/audio_dsp.h (KaldiFbank, KaldiFrameCount, Preemphasis),
# fixtures/audio_kaldi_torchaudio.json (reference/generate_audio_kaldi_fixtures.py,
# run from the oracle venv).
add_executable(test_oracle_audio_kaldi
    tests/oracle/test_oracle_audio_kaldi.cpp
)
target_include_directories(test_oracle_audio_kaldi PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_kaldi PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_kaldi PRIVATE
    CYXWIZ_AUDIO_KALDI_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_kaldi_torchaudio.json")
set_target_properties(test_oracle_audio_kaldi PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: PCEN, chroma and values per frame against librosa (TOFIX251 251.21c) =====
# cyxwiz/audio_dsp.h (Pcen, ChromaFilterbank, ChromaSpectrogram, RmsEnergy,
# ZeroCrossingRate, SpectralCentroid, SpectralBandwidth, SpectralRolloff),
# fixtures/audio_measures_librosa.json (reference/generate_audio_measures_fixtures.py,
# run from the librosa venv).
add_executable(test_oracle_audio_measures
    tests/oracle/test_oracle_audio_measures.cpp
)
target_include_directories(test_oracle_audio_measures PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_measures PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_measures PRIVATE
    CYXWIZ_AUDIO_MEASURES_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_measures_librosa.json")
set_target_properties(test_oracle_audio_measures PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: voice activity and silence trimming against the rule in float64 (TOFIX251 251.21b) =====
# cyxwiz/audio_dsp.h (VoiceActivity, TrimSilence),
# fixtures/audio_activity_reference.json (reference/generate_audio_activity_fixtures.py).
add_executable(test_oracle_audio_activity
    tests/oracle/test_oracle_audio_activity.cpp
)
target_include_directories(test_oracle_audio_activity PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_activity PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_activity PRIVATE
    CYXWIZ_AUDIO_ACTIVITY_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_activity_reference.json")
set_target_properties(test_oracle_audio_activity PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: recordings brought to one level against torch and torchaudio (TOFIX137) =====
# cyxwiz/audio_dsp.h (EvenLevel, ValidateLevel),
# fixtures/audio_level_reference.json (reference/generate_audio_level_fixtures.py, run
# from the oracle venv).
add_executable(test_oracle_audio_level
    tests/oracle/test_oracle_audio_level.cpp
)
target_include_directories(test_oracle_audio_level PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_level PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_level PRIVATE
    CYXWIZ_AUDIO_LEVEL_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_level_reference.json")
set_target_properties(test_oracle_audio_level PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: a mask on a sound's spectrum, back to sound (TOFIX251 251.21d) =====
# cyxwiz/audio_layers.h (ApplyMaskModule) and, by own lengths, cyxwiz/audio_dsp.h
# (Stft, StftAdjoint, InverseStft, InverseStftAdjoint, ValidateInverseStft),
# fixtures/apply_mask_pytorch.json (reference/generate_apply_mask_fixtures.py, run
# from the oracle venv).
add_executable(test_oracle_apply_mask
    tests/oracle/test_oracle_apply_mask.cpp
)
target_include_directories(test_oracle_apply_mask PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_apply_mask PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_apply_mask PRIVATE
    CYXWIZ_APPLY_MASK_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/apply_mask_pytorch.json")
set_target_properties(test_oracle_apply_mask PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: the losses that compare sounds (TOFIX251 251.21d) =====
# cyxwiz/losses/audio.h (SISDRLoss, MultiResolutionStftLoss), alone and behind
# Apply Mask, fixtures/sound_losses_pytorch.json
# (reference/generate_sound_loss_fixtures.py, run from the oracle venv).
add_executable(test_oracle_sound_losses
    tests/oracle/test_oracle_sound_losses.cpp
)
target_include_directories(test_oracle_sound_losses PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_sound_losses PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_sound_losses PRIVATE
    CYXWIZ_SOUND_LOSSES_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/sound_losses_pytorch.json")
set_target_properties(test_oracle_sound_losses PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: a speaker model's layers and loss (TOFIX251 251.21e) =====
# AttentivePoolModule, CosineDenseModule, SequenceSqueezeExcitationModule
# (cyxwiz/sequential.h) and AngularMarginLoss (cyxwiz/losses/classification.h),
# fixtures/speaker_layers_pytorch.json
# (reference/generate_speaker_layer_fixtures.py, run from the oracle venv).
add_executable(test_oracle_speaker_layers
    tests/oracle/test_oracle_speaker_layers.cpp
)
target_include_directories(test_oracle_speaker_layers PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_speaker_layers PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_speaker_layers PRIVATE
    CYXWIZ_SPEAKER_LAYERS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/speaker_layers_pytorch.json")
set_target_properties(test_oracle_speaker_layers PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: two encoders that learn matching pairs (TOFIX222) =====
# PairedEmbeddings (cyxwiz/layers/paired_embeddings.h) and MatchingPairsLoss
# (cyxwiz/losses/matching_pairs.h), fixtures/matching_pairs_pytorch.json
# (reference/generate_matching_pairs_fixtures.py, run from the oracle venv).
# The backend's src folder: the observer of copies to the host.
add_executable(test_oracle_matching_pairs
    tests/oracle/test_oracle_matching_pairs.cpp
)
target_include_directories(test_oracle_matching_pairs PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_link_libraries(test_oracle_matching_pairs PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_matching_pairs PRIVATE
    CYXWIZ_MATCHING_PAIRS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/matching_pairs_pytorch.json")
set_target_properties(test_oracle_matching_pairs PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The time and memory of a step of the two as the batch grows.
add_executable(cyxwiz-bench-matching-pairs tests/tool_bench_matching_pairs.cpp)
target_include_directories(cyxwiz-bench-matching-pairs PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(cyxwiz-bench-matching-pairs PRIVATE cyxwiz-backend)

# ===== Oracle: every pair of rows compared (TOFIX251 251.21e) =====
# ComputePairVerification (core/metric_learning_metrics.h): equal error rate,
# threshold and detection cost, fixtures/pair_verification_numpy.json
# (reference/generate_pair_verification_fixtures.py, run from the oracle venv).
add_executable(test_oracle_pair_verification
    tests/oracle/test_oracle_pair_verification.cpp
)
target_include_directories(test_oracle_pair_verification PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_oracle_pair_verification PRIVATE
    cyxwiz-training-core nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_pair_verification PRIVATE
    CYXWIZ_PAIR_VERIFICATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/pair_verification_numpy.json")
if(WIN32)
    target_compile_definitions(test_oracle_pair_verification PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_oracle_pair_verification PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: the best right answer of each row (TOFIX222) =====
# SearchRows (core/metric_learning_metrics.h), which Retrieval Metrics and the
# recall of matching pairs read: fixtures/row_search_numpy.json
# (reference/generate_row_search_fixtures.py, run from the oracle venv).
add_executable(test_oracle_row_search
    tests/oracle/test_oracle_row_search.cpp
)
target_include_directories(test_oracle_row_search PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_oracle_row_search PRIVATE
    cyxwiz-training-core nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_row_search PRIVATE
    CYXWIZ_ROW_SEARCH_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/row_search_numpy.json")
if(WIN32)
    target_compile_definitions(test_oracle_row_search PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_oracle_row_search PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Oracle: the pitch of speech (TOFIX251 251.20b) =====
# audio::MeasurePitch (cyxwiz/audio_dsp.h) against the paper's sums in float64,
# fixtures/audio_pitch_reference.json (reference/generate_audio_pitch_fixtures.py),
# and against tones of a known pitch.
add_executable(test_oracle_audio_pitch
    tests/oracle/test_oracle_audio_pitch.cpp
)
target_include_directories(test_oracle_audio_pitch PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_pitch PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_pitch PRIVATE
    CYXWIZ_AUDIO_PITCH_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_pitch_reference.json")
set_target_properties(test_oracle_audio_pitch PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The same measurement on real speech: examples/datasets/spoken_digits against
# librosa's pYIN, fixtures/audio_pitch_digits_librosa.json
# (reference/generate_audio_pitch_digits_fixtures.py).
add_executable(test_oracle_audio_pitch_digits
    tests/oracle/test_oracle_audio_pitch_digits.cpp
)
target_include_directories(test_oracle_audio_pitch_digits PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(test_oracle_audio_pitch_digits PRIVATE nlohmann_json::nlohmann_json cyxwiz-backend)
target_compile_definitions(test_oracle_audio_pitch_digits PRIVATE
    CYXWIZ_AUDIO_PITCH_DIGITS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/audio_pitch_digits_librosa.json")
set_target_properties(test_oracle_audio_pitch_digits PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Benchmark: Conv2D provider vs ArrayFire/native (TOFIX140 A1b), not a ctest =====
add_executable(benchmark_conv2d_provider
    tests/benchmarks_conv2d_provider.cpp
)
target_include_directories(benchmark_conv2d_provider PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(benchmark_conv2d_provider PRIVATE
    cyxwiz-backend
)
set_target_properties(benchmark_conv2d_provider PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: the whole small-MLP kernels against the model's layers (TOFIX206 3.2) =====
add_executable(test_fused_mlp
    tests/test_fused_mlp.cpp
)
target_include_directories(test_fused_mlp PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_fused_mlp PRIVATE
    cyxwiz-backend
)
set_target_properties(test_fused_mlp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(WIN32)
    target_compile_definitions(test_fused_mlp PRIVATE NOMINMAX)
endif()

# ===== Test: a supervised model's Dense chains on the fused kernels (TOFIX116 S5 item 3) =====
add_executable(test_dense_chains
    tests/test_dense_chains.cpp
)
configure_training_executor_harness(test_dense_chains)

# ===== Test: one Adam step for several optimizers against the existing path (TOFIX206 3.2 C) =====
add_executable(test_fused_adam
    tests/test_fused_adam.cpp
)
target_include_directories(test_fused_adam PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_fused_adam PRIVATE
    cyxwiz-backend
)
set_target_properties(test_fused_adam PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(WIN32)
    target_compile_definitions(test_fused_adam PRIVATE NOMINMAX)
endif()

# ===== Test: PPO's provider kernels against the ArrayFire path (TOFIX206 3.2 B) =====
add_executable(test_fused_ppo
    tests/test_fused_ppo.cpp
)
target_include_directories(test_fused_ppo PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_fused_ppo PRIVATE
    cyxwiz-backend
)
set_target_properties(test_fused_ppo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(WIN32)
    target_compile_definitions(test_fused_ppo PRIVATE NOMINMAX)
endif()
add_test(NAME fused_ppo_parity COMMAND test_fused_ppo)

# ===== Test: the RL provider calls report to the dispatch and follow its policy (TOFIX233 B) =====
add_executable(test_rl_provider_dispatch
    tests/test_rl_provider_dispatch.cpp
    src/core/rl/learner_networks.cpp
    src/core/fused_work_limit.cpp
)
target_include_directories(test_rl_provider_dispatch PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(test_rl_provider_dispatch PRIVATE
    cyxwiz-backend
)
set_target_properties(test_rl_provider_dispatch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(WIN32)
    target_compile_definitions(test_rl_provider_dispatch PRIVATE NOMINMAX)
endif()

# ===== Test: one training run per GPU on this machine (TOFIX206 3.2 E) =====
add_executable(test_gpu_run_lease
    tests/test_gpu_run_lease.cpp
)
target_link_libraries(test_gpu_run_lease PRIVATE cyxwiz-training-core)
if(WIN32)
    target_compile_definitions(test_gpu_run_lease PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
add_test(NAME gpu_run_lease COMMAND test_gpu_run_lease)

# ===== Tool: a CUDA call counter loaded into any process (TOFIX206 3.2) =====
# CUDA_INJECTION64_PATH=<this dll> counts kernel launches, waits and copies
# (CUPTI callbacks, no administrator rights); a development tool.
find_package(CUDAToolkit QUIET)
if(WIN32 AND CUDAToolkit_FOUND AND TARGET CUDA::cupti)
    add_library(cyxwiz-cuda-call-counter SHARED tests/tools/cuda_call_counter.cpp)
    target_link_libraries(cyxwiz-cuda-call-counter PRIVATE CUDA::cupti)
    set_target_properties(cyxwiz-cuda-call-counter PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# ===== Benchmark: word2vec and GloVe on a real corpus (TOFIX152), not a ctest =====
add_executable(benchmark_word_vectors
    tests/benchmarks_word_vectors.cpp
)
target_include_directories(benchmark_word_vectors PRIVATE
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)
target_link_libraries(benchmark_word_vectors PRIVATE
    cyxwiz-backend
)
set_target_properties(benchmark_word_vectors PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Smoke: a CNN trained on real images (TOFIX140 A1b), not a ctest =====
add_executable(test_cnn_image_training_smoke
    tests/test_cnn_image_training_smoke.cpp
)
target_link_libraries(test_cnn_image_training_smoke PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cnn_image_training_smoke PRIVATE cyxwiz-image-cv)
target_link_libraries(test_cnn_image_training_smoke PRIVATE cyxwiz-training-core)

target_include_directories(test_cnn_image_training_smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_cnn_image_training_smoke PRIVATE
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_cnn_image_training_smoke PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
else()
endif()

set_target_properties(test_cnn_image_training_smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

target_include_directories(test_cnn_image_training_smoke PRIVATE ${OpenCV_INCLUDE_DIRS} ${Stb_INCLUDE_DIR})
target_link_libraries(test_cnn_image_training_smoke PRIVATE ${OpenCV_LIBS})

# ===== Test: image transform nodes in a training graph (TOFIX140) =====
add_executable(test_image_transform_graph
    tests/test_image_transform_graph.cpp
)
target_link_libraries(test_image_transform_graph PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_image_transform_graph PRIVATE cyxwiz-image-cv)
target_link_libraries(test_image_transform_graph PRIVATE
    cyxwiz-training-core
    OpenSSL::Crypto
    Arrow::arrow_shared
    Parquet::parquet_shared
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
    ${OpenCV_LIBS}
)
target_include_directories(test_image_transform_graph PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
    ${Stb_INCLUDE_DIR}
)
if(WIN32)
    target_compile_definitions(test_image_transform_graph PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
set_target_properties(test_image_transform_graph PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME image_transform_graph_contract COMMAND test_image_transform_graph)

# ===== Test: Quality Analyzer dialog view model (TOFIX140) =====
add_executable(test_quality_analyzer_presentation
    tests/test_quality_analyzer_presentation.cpp
)
target_link_libraries(test_quality_analyzer_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_quality_analyzer_presentation PRIVATE
    cyxwiz-backend
    Arrow::arrow_shared
    nlohmann_json::nlohmann_json
    spdlog::spdlog
)
target_include_directories(test_quality_analyzer_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_compile_definitions(test_quality_analyzer_presentation PRIVATE NOMINMAX)
endif()
set_target_properties(test_quality_analyzer_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME quality_analyzer_presentation COMMAND test_quality_analyzer_presentation)

# ===== Test: the canvas Freeze actions and the Trainable / Frozen count (TOFIX178 1.9e) =====
add_executable(test_freeze_actions
    tests/test_freeze_actions.cpp
)
target_link_libraries(test_freeze_actions PRIVATE cyxwiz-engine-lib)
target_compile_features(test_freeze_actions PRIVATE cxx_std_20)
target_include_directories(test_freeze_actions PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_freeze_actions PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
set_target_properties(test_freeze_actions PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME freeze_actions COMMAND test_freeze_actions)

# ===== Test: the Data Loader dialog's weights file card and match report (TOFIX178 1.9d) =====
add_executable(test_weight_report_presentation
    tests/test_weight_report_presentation.cpp
)
target_link_libraries(test_weight_report_presentation PRIVATE cyxwiz-engine-lib)
target_compile_features(test_weight_report_presentation PRIVATE cxx_std_20)
target_include_directories(test_weight_report_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_weight_report_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME weight_report_presentation COMMAND test_weight_report_presentation)

# ===== Test: Word Embeddings dialog view model (TOFIX152) =====
add_executable(test_word_embeddings_presentation
    tests/test_word_embeddings_presentation.cpp
)
target_link_libraries(test_word_embeddings_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_word_embeddings_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_word_embeddings_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME word_embeddings_presentation COMMAND test_word_embeddings_presentation)

# ===== Test: word-vector runs on the Training Dashboard (TOFIX152) =====
add_executable(test_word_vector_runs
    tests/test_word_vector_runs.cpp
)
target_link_libraries(test_word_vector_runs PRIVATE cyxwiz-engine-lib)
target_include_directories(test_word_vector_runs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_word_vector_runs PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME word_vector_runs COMMAND test_word_vector_runs)

# ===== Test: Properties panel view model (TOFIX129 A7) =====
add_executable(test_properties_presentation
    tests/test_properties_presentation.cpp
)
target_link_libraries(test_properties_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_properties_presentation PRIVATE cyxwiz-training-core)

target_include_directories(test_properties_presentation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
)

target_link_libraries(test_properties_presentation PRIVATE
    imgui::imgui
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_properties_presentation PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_properties_presentation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
add_test(NAME properties_presentation_contract COMMAND test_properties_presentation)

# ===== Test: Active Device Runtime Truth =====
add_executable(test_device_runtime_truth
    tests/test_device_runtime_truth.cpp
)

target_link_libraries(test_device_runtime_truth PRIVATE
    cyxwiz-backend
    spdlog::spdlog
)

if(WIN32)
    target_compile_definitions(test_device_runtime_truth PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_device_runtime_truth PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_test(NAME device_runtime_truth COMMAND test_device_runtime_truth)

# ===== Test: Prepared Data Cache (TOFIX178 S0-e2) =====
add_executable(test_prepared_data_cache
    tests/test_prepared_data_cache.cpp
)
target_link_libraries(test_prepared_data_cache PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_prepared_data_cache PRIVATE cyxwiz-training-core)

target_include_directories(test_prepared_data_cache PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${Stb_INCLUDE_DIR}
)

target_link_libraries(test_prepared_data_cache PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_prepared_data_cache PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_prepared_data_cache PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
# ===== Test: Materialization Cache =====
add_executable(test_materialization_cache
    tests/test_materialization_cache.cpp
)
target_link_libraries(test_materialization_cache PRIVATE cyxwiz-engine-lib)

target_include_directories(test_materialization_cache PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(test_materialization_cache PRIVATE
    Arrow::arrow_shared
    cyxwiz-backend
)

if(WIN32)
    target_compile_definitions(test_materialization_cache PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_materialization_cache PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ===== Test: Large Text File Paging =====
add_executable(test_large_text_file
    tests/test_large_text_file.cpp
)
target_link_libraries(test_large_text_file PRIVATE cyxwiz-engine-lib)

target_include_directories(test_large_text_file PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(WIN32)
    target_compile_definitions(test_large_text_file PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
endif()

set_target_properties(test_large_text_file PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
foreach(data_convert_target IN ITEMS cyxwiz-engine-objects test_data_convert_service
        test_excel_table_adapter test_data_convert_reload)
    cyxwiz_target_data_convert(${data_convert_target})
endforeach()

# ===== ASan Memory Test (standalone, no vcpkg deps) =====
if(CYXWIZ_ENABLE_ASAN)
    add_executable(test_asan_memory
        tests/test_asan_memory.cpp
    )

    target_include_directories(test_asan_memory PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    # Apply ASan to this target
    target_enable_asan(test_asan_memory)

    if(WIN32)
        target_compile_definitions(test_asan_memory PRIVATE
            _CRT_SECURE_NO_WARNINGS
            NOMINMAX
        )
    endif()

    set_target_properties(test_asan_memory PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    message(STATUS "ASan memory test enabled - run test_asan_memory to verify")
endif()



# Graph replacement admission has no renderer or backend dependencies.
add_executable(test_graph_replacement_policy tests/test_graph_replacement_policy.cpp)
target_include_directories(test_graph_replacement_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_graph_replacement_policy PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Native package storage, dtype and conversion contract.
add_executable(test_cyxmodel_archive
    tests/test_cyxmodel_archive.cpp
)
target_link_libraries(test_cyxmodel_archive PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cyxmodel_archive PRIVATE cyxwiz-backend nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt)
set_target_properties(test_cyxmodel_archive PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Generic bounded ZIP text reader; Data Input integration is tracked in tofix115.
add_executable(test_archive_text_source
    tests/test_archive_text_source.cpp)
target_link_libraries(test_archive_text_source PRIVATE cyxwiz-engine-lib)
target_compile_features(test_archive_text_source PRIVATE cxx_std_20)
target_include_directories(test_archive_text_source PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_archive_text_source PRIVATE Arrow::arrow_shared LibArchive::LibArchive cyxwiz-backend)
# The pipeline's archive input and the plain text file cut into documents
# (TOFIX248), which reads ZIPs through it; their users link cyxwiz-engine-lib.
target_sources(cyxwiz-engine-objects PRIVATE src/core/archive_text_source.cpp src/core/plain_text_source.cpp)
target_link_libraries(cyxwiz-engine-objects PUBLIC LibArchive::LibArchive)
set_target_properties(test_archive_text_source PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# A plain text file read as a table of documents (TOFIX248).
add_executable(test_plain_text_source tests/test_plain_text_source.cpp)
target_link_libraries(test_plain_text_source PRIVATE cyxwiz-engine-lib)
if(WIN32)
    target_compile_definitions(test_plain_text_source PRIVATE NOMINMAX)
endif()
set_target_properties(test_plain_text_source PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME plain_text_source COMMAND test_plain_text_source)

# Optional HTML provider is shared by all executables owning pipeline execution
# (they link cyxwiz-engine-lib).
cyxwiz_target_html_parser(cyxwiz-engine-objects)
add_executable(test_html_document_text tests/test_html_document_text.cpp)
cyxwiz_target_html_parser(test_html_document_text)
target_include_directories(test_html_document_text PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_html_document_text PRIVATE Arrow::arrow_shared nlohmann_json::nlohmann_json)
set_target_properties(test_html_document_text PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_executable(test_html_document_text_unavailable tests/test_html_document_text.cpp src/core/html_document_text.cpp)
target_include_directories(test_html_document_text_unavailable PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_html_document_text_unavailable PRIVATE Arrow::arrow_shared nlohmann_json::nlohmann_json)
set_target_properties(test_html_document_text_unavailable PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# NodeType numbers are saved in every graph: the test fails to compile when one moves.
add_executable(test_node_type_numbers tests/test_node_type_numbers.cpp)
target_include_directories(test_node_type_numbers PRIVATE src)
set_target_properties(test_node_type_numbers PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_node_type_numbers COMMAND test_node_type_numbers)

# The backend's log lines reach the host's logger (cyxwiz::UseHostLogger).
add_executable(test_backend_host_logger tests/test_backend_host_logger.cpp)
target_link_libraries(test_backend_host_logger PRIVATE cyxwiz-backend spdlog::spdlog)
set_target_properties(test_backend_host_logger PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_backend_host_logger COMMAND test_backend_host_logger)

# Visual subgraph persistence uses the actual node factory, without renderer startup.
add_executable(test_subgraph_document tests/test_subgraph_document.cpp
    src/gui/node_editor_nodes.cpp)
target_link_libraries(test_subgraph_document PRIVATE cyxwiz-engine-lib)
target_include_directories(test_subgraph_document PRIVATE src external/imnodes)
target_compile_definitions(test_subgraph_document PRIVATE CYXWIZ_NODE_FACTORY_ONLY NOMINMAX)
target_link_libraries(test_subgraph_document PRIVATE imgui::imgui nlohmann_json::nlohmann_json
    spdlog::spdlog cyxwiz-backend)
set_target_properties(test_subgraph_document PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME subgraph_document COMMAND test_subgraph_document)

# Expanded subgraph presentation and boundary projection, with headless ImGui input.
add_executable(test_subgraph_presentation tests/test_subgraph_presentation.cpp)
target_link_libraries(test_subgraph_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_subgraph_presentation PRIVATE src external/imnodes)
target_link_libraries(test_subgraph_presentation PRIVATE imgui::imgui nlohmann_json::nlohmann_json)
set_target_properties(test_subgraph_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# SQL step presentation model (TOFIX146): query outline, check rules, input names.
add_executable(test_sql_step_presentation tests/test_sql_step_presentation.cpp)
target_link_libraries(test_sql_step_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_sql_step_presentation PRIVATE src)
target_compile_definitions(test_sql_step_presentation PRIVATE
    CYXWIZ_SQL_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sql/tier1_paragraphs.sql")
set_target_properties(test_sql_step_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME SqlStepPresentation COMMAND test_sql_step_presentation)

# Inputs a user adds, names and removes: names, pins, Properties rows and the
# canvas's own edits and link drag, with headless ImGui input.
add_executable(test_named_inputs tests/test_named_inputs.cpp)
target_link_libraries(test_named_inputs PRIVATE cyxwiz-engine-lib)
target_include_directories(test_named_inputs PRIVATE src)
set_target_properties(test_named_inputs PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME NamedInputs COMMAND test_named_inputs)

# SQL Workbench plan model (TOFIX146 board 4): DuckDB plan JSON of the real tier1 query.
add_executable(test_sql_plan tests/test_sql_plan.cpp)
target_link_libraries(test_sql_plan PRIVATE cyxwiz-engine-lib)
target_include_directories(test_sql_plan PRIVATE src)
target_link_libraries(test_sql_plan PRIVATE nlohmann_json::nlohmann_json)
target_compile_definitions(test_sql_plan PRIVATE CYXWIZ_SQL_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sql")
set_target_properties(test_sql_plan PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME SqlPlan COMMAND test_sql_plan)

# SQL Workbench editing helpers (TOFIX146 4b-2).
add_executable(test_sql_editing tests/test_sql_editing.cpp)
target_link_libraries(test_sql_editing PRIVATE cyxwiz-engine-lib)
target_include_directories(test_sql_editing PRIVATE src)
target_compile_definitions(test_sql_editing PRIVATE CYXWIZ_SQL_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sql")
set_target_properties(test_sql_editing PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME SqlEditing COMMAND test_sql_editing)

# Guided SQL steps (TOFIX146 step 5); DuckDB runs them in the routing test --guided.
add_executable(test_guided_sql tests/test_guided_sql.cpp)
target_link_libraries(test_guided_sql PRIVATE cyxwiz-engine-lib)
target_include_directories(test_guided_sql PRIVATE src)
target_link_libraries(test_guided_sql PRIVATE nlohmann_json::nlohmann_json)
set_target_properties(test_guided_sql PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME GuidedSql COMMAND test_guided_sql)

# Data Studio Explore tabs' words (TOFIX129 D1).
add_executable(test_explore_presentation tests/test_explore_presentation.cpp)
target_link_libraries(test_explore_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_explore_presentation PRIVATE src)
target_link_libraries(test_explore_presentation PRIVATE nlohmann_json::nlohmann_json)
set_target_properties(test_explore_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME ExplorePresentation COMMAND test_explore_presentation)

# Data Studio > Prepare's scale / power / log step view (TOFIX129 D2).
add_executable(test_transform_step_presentation tests/test_transform_step_presentation.cpp)
target_link_libraries(test_transform_step_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_transform_step_presentation PRIVATE src)
target_link_libraries(test_transform_step_presentation PRIVATE cyxwiz-backend Arrow::arrow_shared nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_transform_step_presentation PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_transform_step_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME TransformStepPresentation COMMAND test_transform_step_presentation)

# Data Studio > Explore Tests and Regression (TOFIX129 D3).
add_executable(test_stats_explore tests/test_stats_explore.cpp)
target_link_libraries(test_stats_explore PRIVATE cyxwiz-engine-lib)
target_include_directories(test_stats_explore PRIVATE src)
target_link_libraries(test_stats_explore PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_stats_explore PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_stats_explore PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME StatsExplore COMMAND test_stats_explore)

# Data Studio > Explore > Time to event (TOFIX269 269.3): Kaplan-Meier and the
# log-rank test against lifelines (the time-to-event fixture), and the answer
# read through a query.
add_executable(test_time_to_event_explore tests/test_time_to_event_explore.cpp)
target_link_libraries(test_time_to_event_explore PRIVATE cyxwiz-engine-lib)
target_include_directories(test_time_to_event_explore PRIVATE src)
target_link_libraries(test_time_to_event_explore PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
target_compile_definitions(test_time_to_event_explore PRIVATE
    CYXWIZ_TIME_TO_EVENT_FIXTURE="${CYXWIZ_TIME_TO_EVENT_FIXTURE_FILE}")
if(WIN32)
    target_compile_definitions(test_time_to_event_explore PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_time_to_event_explore PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME TimeToEventExplore COMMAND test_time_to_event_explore)

# Timing of the time series fits on a long series (TOFIX129 D6); prints, not a check.
add_executable(bench_time_series_long tests/bench_time_series_long.cpp)
target_include_directories(bench_time_series_long PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(bench_time_series_long PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(bench_time_series_long PRIVATE NOMINMAX _USE_MATH_DEFINES)
endif()
set_target_properties(bench_time_series_long PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# How long the SVM classifier takes to fit the decision boundary example's sets (prints; not a check).
add_executable(bench_svm_classifier tests/bench_svm_classifier.cpp)
target_include_directories(bench_svm_classifier PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include)
target_link_libraries(bench_svm_classifier PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(bench_svm_classifier PRIVATE NOMINMAX)
endif()
set_target_properties(bench_svm_classifier PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")


# Data Studio > Explore > Series and Forecast (TOFIX129 D6): reading, steps, periods, the held-out check, words.
add_executable(test_series_explore tests/test_series_explore.cpp)
target_link_libraries(test_series_explore PRIVATE cyxwiz-engine-lib)
target_include_directories(test_series_explore PRIVATE src)
target_link_libraries(test_series_explore PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_series_explore PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
target_compile_definitions(test_series_explore PRIVATE
    CYXWIZ_AIRLINE_CSV="${CMAKE_SOURCE_DIR}/examples/datasets/airline_passengers.csv")
set_target_properties(test_series_explore PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME SeriesExplore COMMAND test_series_explore)

# Data Studio > Explore > Signal (TOFIX129 D7): the model over the signal backend.
add_executable(test_signal_explore tests/test_signal_explore.cpp)
target_link_libraries(test_signal_explore PRIVATE cyxwiz-engine-lib)
target_include_directories(test_signal_explore PRIVATE src)
target_link_libraries(test_signal_explore PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_signal_explore PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
target_compile_definitions(test_signal_explore PRIVATE
    CYXWIZ_AIRLINE_CSV="${CMAKE_SOURCE_DIR}/examples/datasets/airline_passengers.csv")
set_target_properties(test_signal_explore PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME SignalExplore COMMAND test_signal_explore)

# Data Studio > Explore > Text (TOFIX129 D8): the model over the text backend.
add_executable(test_text_explore tests/test_text_explore.cpp)
target_link_libraries(test_text_explore PRIVATE cyxwiz-engine-lib)
target_include_directories(test_text_explore PRIVATE src)
target_link_libraries(test_text_explore PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_text_explore PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_text_explore PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME TextExplore COMMAND test_text_explore)

# Tools > Linear Algebra (TOFIX129 D9): the window's answers against numpy.
add_executable(test_linear_algebra_presentation tests/test_linear_algebra_presentation.cpp)
target_link_libraries(test_linear_algebra_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_linear_algebra_presentation PRIVATE src)
target_link_libraries(test_linear_algebra_presentation PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
target_compile_definitions(test_linear_algebra_presentation PRIVATE
    CYXWIZ_LINEAR_ALGEBRA_PRESENTATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/linear_algebra_presentation.json")
if(WIN32)
    target_compile_definitions(test_linear_algebra_presentation PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_linear_algebra_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME LinearAlgebraPresentation COMMAND test_linear_algebra_presentation)

# Tools > Optimization and Calculus: the window's model (TOFIX129 D10).
add_executable(test_optimization_presentation tests/test_optimization_presentation.cpp)
target_link_libraries(test_optimization_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_optimization_presentation PRIVATE src)
target_link_libraries(test_optimization_presentation PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
target_compile_definitions(test_optimization_presentation PRIVATE
    CYXWIZ_OPTIMIZATION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/computation_truth/fixtures/optimization_truth.json")
if(MSVC)
    target_compile_definitions(test_optimization_presentation PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_optimization_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME OptimizationPresentation COMMAND test_optimization_presentation)

# What the Utilities window shows (TOFIX129 D12), from real Utilities results.
add_executable(test_utilities_presentation tests/test_utilities_presentation.cpp)
target_link_libraries(test_utilities_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_utilities_presentation PRIVATE src)
target_link_libraries(test_utilities_presentation PRIVATE cyxwiz-backend)
if(MSVC)
    target_compile_definitions(test_utilities_presentation PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_utilities_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME UtilitiesPresentation COMMAND test_utilities_presentation)

# The Monitor window's figures: the system probe and the sampler (no backend).
add_executable(test_system_metrics tests/test_system_metrics.cpp)
target_link_libraries(test_system_metrics PRIVATE cyxwiz-engine-lib)
target_include_directories(test_system_metrics PRIVATE src)
find_package(Threads REQUIRED)
target_link_libraries(test_system_metrics PRIVATE Threads::Threads)
if(WIN32)
    target_compile_definitions(test_system_metrics PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_system_metrics PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME SystemMetrics COMMAND test_system_metrics)
add_executable(test_monitor_presentation tests/test_monitor_presentation.cpp)
target_link_libraries(test_monitor_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_monitor_presentation PRIVATE src)
target_link_libraries(test_monitor_presentation PRIVATE Threads::Threads)
if(WIN32)
    target_compile_definitions(test_monitor_presentation PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_monitor_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME MonitorPresentation COMMAND test_monitor_presentation)

# Work told to macOS (core/app_activity), in a program without a window.
add_executable(test_app_activity tests/test_app_activity.cpp src/core/app_activity.cpp)
target_link_libraries(test_app_activity PRIVATE spdlog::spdlog)
target_include_directories(test_app_activity PRIVATE src)
set_target_properties(test_app_activity PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME AppActivity COMMAND test_app_activity)

add_executable(test_frame_times tests/test_frame_times.cpp)
target_link_libraries(test_frame_times PRIVATE cyxwiz-engine-lib)
target_include_directories(test_frame_times PRIVATE src)
set_target_properties(test_frame_times PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME FrameTimes COMMAND test_frame_times)

add_executable(test_runtime_timeline_layout tests/test_runtime_timeline_layout.cpp)
target_include_directories(test_runtime_timeline_layout PRIVATE src)
set_target_properties(test_runtime_timeline_layout PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME RuntimeTimelineLayout COMMAND test_runtime_timeline_layout)
# The same figures against psutil (a skip where psutil is not installed).
if(Python3_EXECUTABLE)
    add_test(NAME system_metrics_psutil
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_system_metrics.py" "$<TARGET_FILE:test_system_metrics>")
    set_tests_properties(system_metrics_psutil PROPERTIES SKIP_RETURN_CODE 77)
endif()

# The word map (TOFIX129 D8, M-1 .. M-8): words placed, layouts, clusters, groups.
add_executable(test_word_map tests/test_word_map.cpp)
target_link_libraries(test_word_map PRIVATE cyxwiz-engine-lib)
target_include_directories(test_word_map PRIVATE src)
target_link_libraries(test_word_map PRIVATE cyxwiz-backend)
if(WIN32)
    target_compile_definitions(test_word_map PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_word_map PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME WordMap COMMAND test_word_map)

# Data Studio > Explore > Groups and Projection (TOFIX129 D5), against scikit-learn / scipy.
add_executable(test_groups_explore tests/test_groups_explore.cpp)
target_link_libraries(test_groups_explore PRIVATE cyxwiz-engine-lib)
target_include_directories(test_groups_explore PRIVATE src)
target_link_libraries(test_groups_explore PRIVATE cyxwiz-training-core)
target_link_libraries(test_groups_explore PRIVATE cyxwiz-backend Arrow::arrow_shared Parquet::parquet_shared duckdb
    spdlog::spdlog fmt::fmt nlohmann_json::nlohmann_json)
if(WIN32)
    target_compile_definitions(test_groups_explore PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
target_compile_definitions(test_groups_explore PRIVATE
    CYXWIZ_GROUPS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/groups_sklearn.json")
set_target_properties(test_groups_explore PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME GroupsExplore COMMAND test_groups_explore)

# Shared task cancellation gate; real task and trace implementations.
add_executable(test_async_task_cancellation tests/test_async_task_cancellation.cpp)
target_link_libraries(test_async_task_cancellation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_async_task_cancellation PRIVATE cyxwiz-training-core)
target_include_directories(test_async_task_cancellation PRIVATE src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_link_libraries(test_async_task_cancellation PRIVATE cyxwiz-backend
    spdlog::spdlog nlohmann_json::nlohmann_json)
if(WIN32)
    target_link_libraries(test_async_task_cancellation PRIVATE Psapi)
    target_compile_definitions(test_async_task_cancellation PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_async_task_cancellation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# tofix94: atomic crash heartbeat under concurrent reads.
add_executable(test_crash_heartbeat_atomic tests/test_crash_heartbeat_atomic.cpp)
target_link_libraries(test_crash_heartbeat_atomic PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_crash_heartbeat_atomic PRIVATE cyxwiz-training-core)
target_include_directories(test_crash_heartbeat_atomic PRIVATE src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_link_libraries(test_crash_heartbeat_atomic PRIVATE cyxwiz-backend
    spdlog::spdlog nlohmann_json::nlohmann_json)
if(WIN32)
    target_link_libraries(test_crash_heartbeat_atomic PRIVATE Psapi)
    target_compile_definitions(test_crash_heartbeat_atomic PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_crash_heartbeat_atomic PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The training trace's file writer: routine writes off the recording thread,
# forced writes on disk at once and never replaced by an older snapshot, a
# write pending at a run's start or the process's end kept.
add_executable(test_training_trace_writer tests/test_training_trace_writer.cpp)
target_link_libraries(test_training_trace_writer PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_training_trace_writer PRIVATE cyxwiz-training-core)
target_include_directories(test_training_trace_writer PRIVATE src)
if(WIN32)
    target_compile_definitions(test_training_trace_writer PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_training_trace_writer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME TrainingTraceWriter COMMAND test_training_trace_writer)

add_executable(test_async_task_lifecycle tests/test_async_task_lifecycle.cpp)
target_link_libraries(test_async_task_lifecycle PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_async_task_lifecycle PRIVATE cyxwiz-training-core)
target_include_directories(test_async_task_lifecycle PRIVATE src
    ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
target_link_libraries(test_async_task_lifecycle PRIVATE cyxwiz-backend
    spdlog::spdlog nlohmann_json::nlohmann_json)
if(WIN32)
    target_link_libraries(test_async_task_lifecycle PRIVATE Psapi)
    target_compile_definitions(test_async_task_lifecycle PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
set_target_properties(test_async_task_lifecycle PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_training_progress_estimate tests/test_training_progress_estimate.cpp)

# ===== Test: the Training Dashboard's words on a real run (TOFIX129 B4) =====
add_executable(test_training_dashboard_presentation tests/test_training_dashboard_presentation.cpp)
target_link_libraries(test_training_dashboard_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_training_dashboard_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_training_dashboard_presentation PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_training_dashboard_presentation COMMAND test_training_dashboard_presentation)

# ===== Test: a run's own measure (C-index, SI-SDR gain, ...) in one mechanism (TOFIX251 251.21d) =====
add_executable(test_run_measure tests/test_run_measure.cpp)
target_link_libraries(test_run_measure PRIVATE cyxwiz-engine-lib)
target_include_directories(test_run_measure PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_run_measure PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_run_measure COMMAND test_run_measure)

# ===== Test: the words, figures and picture of a graph that tells people apart (TOFIX251 251.21e) =====
add_executable(test_speaker_presentation tests/test_speaker_presentation.cpp)
target_link_libraries(test_speaker_presentation PRIVATE cyxwiz-engine-lib imgui::imgui)
configure_training_executor_harness(test_speaker_presentation)
if(MSVC)
    target_link_options(test_speaker_presentation PRIVATE /STACK:4194304)
endif()
add_test(NAME test_speaker_presentation COMMAND test_speaker_presentation)

# ===== Test: Train > Resume a run lists a graph's resumable runs (TOFIX242 2.6h) =====
add_executable(test_resume_run_presentation tests/test_resume_run_presentation.cpp)
target_link_libraries(test_resume_run_presentation PRIVATE cyxwiz-engine-lib)
target_include_directories(test_resume_run_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(test_resume_run_presentation PROPERTIES CXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME test_resume_run_presentation COMMAND test_resume_run_presentation)

# ===== Test: cyxwiz-training-core is self-contained (TOFIX118 P2) =====
add_executable(test_training_core_link tests/test_training_core_link.cpp)
target_link_libraries(test_training_core_link PRIVATE cyxwiz-training-core)

# ===== Test: headless graph training job on the core alone (TOFIX118 P2) =====
# ===== Test: numerical gradient check of hand-written gradients (TOFIX125 P2) =====
add_executable(test_extension_gradient_check tests/test_extension_gradient_check.cpp)
target_link_libraries(test_extension_gradient_check PRIVATE cyxwiz-training-core)

# ===== Test: trainable nodes from the example C++ plugin (TOFIX125 P2) =====
add_executable(test_plugin_tensor_nodes
    tests/test_plugin_tensor_nodes.cpp
)
target_link_libraries(test_plugin_tensor_nodes PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_plugin_tensor_nodes PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui)
target_compile_definitions(test_plugin_tensor_nodes PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
add_dependencies(test_plugin_tensor_nodes activation_nodes)

# ===== _cyxwiz_envs: plugin environments in a Python process (TOFIX195 S3.4) =====
# The Engine's plugin host as a Python module, next to pycyxwiz; pycyxwiz.rl
# builds gymnasium environments on it.
if(CYXWIZ_HAS_PYTHON AND TARGET pycyxwiz)
    pybind11_add_module(_cyxwiz_envs
        src/plugin/environment_host_module.cpp
        src/plugin/environment_host_training.cpp
        src/plugin/plugin_manager.cpp
        src/plugin/plugin_pack_trust.cpp
        src/plugin/engine_plugin_context.cpp
        src/plugin/plugin_loader.cpp
        src/plugin/environment_only_plugin.cpp
    )
    # An installed runtime's add-ons load checked against their signed inventory.
    target_link_libraries(_cyxwiz_envs PRIVATE cyxwiz-rl-run cyxwiz-training-core cyxwiz-plugin-host imgui::imgui
        cyxwiz-backend-pack-service cyxwiz-runtime-bootstrap)
    # The static libraries go into a Python module (a shared object): on
    # Linux their code must be position independent (GCC's default -fPIE is
    # not enough for a .so). cyxwiz-backend-pack-maintenance comes in through
    # cyxwiz-backend-pack-service.
    set_target_properties(cyxwiz-training-core cyxwiz-backend-pack-service cyxwiz-runtime-bootstrap
        cyxwiz-backend-pack-maintenance PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # Beside pycyxwiz and the backend DLLs it loads
    set_target_properties(_cyxwiz_envs PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    # Every Engine build brings it, so its plugin API is the Engine's and the packages carry it
    add_dependencies(cyxwiz-engine _cyxwiz_envs)
    if(TARGET cyxwiz-nvidia-provider)
        add_dependencies(_cyxwiz_envs cyxwiz-nvidia-provider)
    endif()
    if(WIN32)
        target_compile_definitions(_cyxwiz_envs PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    endif()
    # Its import, its environments and what it says when something does not fit; needs no numpy or gymnasium
    if(Python3_EXECUTABLE)
        add_test(NAME pycyxwiz_python_rl_host
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/cyxwiz-backend/python/tests/test_python_rl_host.py
                         $<TARGET_FILE_DIR:pycyxwiz> $<TARGET_FILE_DIR:_cyxwiz_envs> $<TARGET_FILE:environment_plugin_cpp>)
        set_tests_properties(pycyxwiz_python_rl_host PROPERTIES LABELS gpu)
        # A graph trained from Python gives the numbers of the Engine's own run
        add_executable(tool_rl_run_reference tests/tool_rl_run_reference.cpp)
        target_link_libraries(tool_rl_run_reference PRIVATE cyxwiz-rl-run)
        add_test(NAME pycyxwiz_python_rl_training
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/cyxwiz-backend/python/tests/test_python_rl_training.py
                         $<TARGET_FILE_DIR:pycyxwiz> $<TARGET_FILE_DIR:_cyxwiz_envs> $<TARGET_FILE:tool_rl_run_reference>
                         ${CMAKE_SOURCE_DIR}/examples/cyxgraph/rl)
    endif()
    # The oracle checks need a Python with numpy and gymnasium (the Engine's
    # python-embed, which also has mujoco and stable_baselines3).
    set(CYXWIZ_RL_ORACLE_PYTHON "" CACHE FILEPATH "Python with gymnasium for the reinforcement learning oracle checks")
    if(CYXWIZ_RL_ORACLE_PYTHON)
        add_test(NAME classic_control_gymnasium
                 COMMAND ${CYXWIZ_RL_ORACLE_PYTHON} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_classic_control_gymnasium.py
                         $<TARGET_FILE_DIR:_cyxwiz_envs>)
        # With numpy and gymnasium it also checks the spaces and the steps
        add_test(NAME pycyxwiz_python_rl_host_numpy
                 COMMAND ${CYXWIZ_RL_ORACLE_PYTHON} ${CMAKE_SOURCE_DIR}/cyxwiz-backend/python/tests/test_python_rl_host.py
                         $<TARGET_FILE_DIR:pycyxwiz> $<TARGET_FILE_DIR:_cyxwiz_envs> $<TARGET_FILE:environment_plugin_cpp>)
        # With numpy it also checks what the trained policy does
        add_test(NAME pycyxwiz_python_rl_training_numpy
                 COMMAND ${CYXWIZ_RL_ORACLE_PYTHON} ${CMAKE_SOURCE_DIR}/cyxwiz-backend/python/tests/test_python_rl_training.py
                         $<TARGET_FILE_DIR:pycyxwiz> $<TARGET_FILE_DIR:_cyxwiz_envs> $<TARGET_FILE:tool_rl_run_reference>
                         ${CMAKE_SOURCE_DIR}/examples/cyxgraph/rl)
    endif()
endif()

# ===== Tool: load plugin folders and check their nodes (TOFIX125 P5 step 5.3) =====
add_executable(cyxwiz-plugin-check
    tests/tool_plugin_check.cpp
)
target_link_libraries(cyxwiz-plugin-check PRIVATE cyxwiz-engine-lib)
target_link_libraries(cyxwiz-plugin-check PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui)
cyxwiz_windows_resources(cyxwiz-plugin-check DESCRIPTION "CyxWiz plugin check")
if(WIN32)
    target_compile_definitions(cyxwiz-plugin-check PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
# A dangerous permission is granted for the run, not waited on (needs the
# activation_nodes example built, as test_plugin_tensor_nodes does).
add_test(NAME plugin_check_permissions
         COMMAND ${CMAKE_COMMAND} -DCHECK=$<TARGET_FILE:cyxwiz-plugin-check>
                 -DPLUGIN=${CMAKE_SOURCE_DIR}/plugins/examples/activation_nodes
                 -DWORK=${CMAKE_CURRENT_BINARY_DIR}/plugin_check_permissions
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/plugin_check_permissions.cmake)
# A plugin that needs another is checked with it running (the same example,
# needing the motor_environment one).
add_test(NAME plugin_check_dependencies
         COMMAND ${CMAKE_COMMAND} -DCHECK=$<TARGET_FILE:cyxwiz-plugin-check>
                 -DPLUGIN=${CMAKE_SOURCE_DIR}/plugins/examples/activation_nodes
                 -DNEEDED=${CMAKE_SOURCE_DIR}/plugins/examples/motor_environment
                 -DWORK=${CMAKE_CURRENT_BINARY_DIR}/plugin_check_dependencies
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/plugin_check_dependencies.cmake)
set_tests_properties(plugin_check_dependencies PROPERTIES TIMEOUT 600)
# --open reads files through the data plugin example and runs its analytic
# (TOFIX181; needs the data_formats example built, as the ALL build does).
add_test(NAME plugin_check_open
         COMMAND ${CMAKE_COMMAND} -DCHECK=$<TARGET_FILE:cyxwiz-plugin-check>
                 -DPLUGIN=${CMAKE_SOURCE_DIR}/plugins/examples/data_formats
                 -DWORK=${CMAKE_CURRENT_BINARY_DIR}/plugin_check_open
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/plugin_check_open.cmake)
# The example that is only an environment keeps every rule the check holds one to
add_test(NAME plugin_check_environment
         COMMAND cyxwiz-plugin-check --scratch ${CMAKE_SOURCE_DIR}/plugins/examples/motor_environment)
set_tests_properties(plugin_check_environment PROPERTIES
    PASS_REGULAR_EXPRESSION "ok   environment MotorTurn-v0 .*all plugins pass" FAIL_REGULAR_EXPRESSION "  FAIL |  note ")

# ===== Test: trainable extension nodes train in a real graph (TOFIX125 P2) =====
add_executable(test_extension_training tests/test_extension_training.cpp)
target_link_libraries(test_extension_training PRIVATE cyxwiz-training-core)
target_compile_definitions(test_extension_training PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")

# Loss nodes from extensions: compile, build, train (TOFIX125 P7 steps 7.2-7.3)
add_executable(test_extension_loss tests/test_extension_loss.cpp)
target_link_libraries(test_extension_loss PRIVATE cyxwiz-training-core)
add_test(NAME extension_loss COMMAND test_extension_loss)

add_executable(test_graph_training_job tests/test_graph_training_job.cpp)
target_link_libraries(test_graph_training_job PRIVATE cyxwiz-training-core)

# ===== Test: one run resolver for the Engine's Train and the headless job =====
# The same configuration resolves to the same recipe whatever the host's
# dataset stores look like; on the training core alone, as a Server Node links.
add_executable(test_run_resolver tests/test_run_resolver.cpp)
target_link_libraries(test_run_resolver PRIVATE cyxwiz-training-core)

# ===== Test: a prefetching batcher answers item lookups as its source does =====
# Items by number, their part and name, the class names (TOFIX242 2.3d, TRN-15).
add_executable(test_prefetch_batcher_forwarding tests/test_prefetch_batcher_forwarding.cpp)
target_link_libraries(test_prefetch_batcher_forwarding PRIVATE cyxwiz-training-core)

# ===== Test: standard training benchmark (TOFIX118 P3) =====
add_executable(test_training_benchmark tests/test_training_benchmark.cpp)
target_link_libraries(test_training_benchmark PRIVATE cyxwiz-training-core)

# ===== Test: measured machine capability (TOFIX118 P3 S2) =====
add_executable(test_machine_capability tests/test_machine_capability.cpp)
target_link_libraries(test_machine_capability PRIVATE cyxwiz-training-core)

# ===== Test: saved graphs with extension nodes, on the core alone (TOFIX125) =====
add_executable(test_extension_graph_document tests/test_extension_graph_document.cpp)
target_link_libraries(test_extension_graph_document PRIVATE cyxwiz-training-core)

# ===== Test: a Data Loader's pins from its saved list, on load and through every change of it, with their links (TOFIX222) =====
add_executable(test_data_loader_pins tests/test_data_loader_pins.cpp)
target_link_libraries(test_data_loader_pins PRIVATE cyxwiz-training-core)
add_test(NAME data_loader_pins COMMAND test_data_loader_pins)

# ===== Test: the pins of a table of recordings bound at Compile, each refusal by its words (TOFIX251 251.13) =====
add_executable(test_graph_compiler_paired tests/test_graph_compiler_paired.cpp)
target_link_libraries(test_graph_compiler_paired PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (two registration
# functions use about 250 KB of stack each).
if(MSVC)
    target_link_options(test_graph_compiler_paired PRIVATE /STACK:4194304)
endif()
add_test(NAME graph_compiler_paired COMMAND test_graph_compiler_paired)

# ===== Test: the Length Regulator at Compile: the frames it makes, its shape, each refusal by its words (TOFIX251 251.16) =====
add_executable(test_length_regulator_compile tests/test_length_regulator_compile.cpp)
target_link_libraries(test_length_regulator_compile PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_length_regulator_compile PRIVATE /STACK:4194304)
endif()
add_test(NAME length_regulator_compile COMMAND test_length_regulator_compile)

# ===== Test: the model cut contract against the examples, hand-checked graphs and the built models =====
add_executable(test_model_cut_contract
    tests/test_model_cut_contract.cpp
    src/gui/node_type_import_registry.cpp
)
target_link_libraries(test_model_cut_contract PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_model_cut_contract PRIVATE /STACK:4194304)
endif()
set_target_properties(test_model_cut_contract PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME model_cut_contract COMMAND test_model_cut_contract)

# ===== Test: the step stores each layer before the next: the same values, less memory =====
add_executable(test_lean_optimizer_step tests/test_lean_optimizer_step.cpp)
target_link_libraries(test_lean_optimizer_step PRIVATE cyxwiz-training-core)
set_target_properties(test_lean_optimizer_step PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME lean_optimizer_step COMMAND test_lean_optimizer_step)

# Time and memory of training steps of a large Dense stack, on the test device (not in ctest).
add_executable(bench_large_dense_step tests/bench_large_dense_step.cpp)
target_link_libraries(bench_large_dense_step PRIVATE cyxwiz-training-core)
if(WIN32)
    target_compile_definitions(bench_large_dense_step PRIVATE NOMINMAX)
    target_link_libraries(bench_large_dense_step PRIVATE psapi)
endif()
set_target_properties(bench_large_dense_step PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: Monotonic Alignment at Compile: Align mode, the made target, the copy rule's exception, each refusal by its words (TOFIX251 251.16a) =====
add_executable(test_monotonic_alignment_compile tests/test_monotonic_alignment_compile.cpp)
target_link_libraries(test_monotonic_alignment_compile PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_monotonic_alignment_compile PRIVATE /STACK:4194304)
endif()
add_test(NAME monotonic_alignment_compile COMMAND test_monotonic_alignment_compile)

# ===== Test: the recordings' pitch at Compile: its parts on the Pitch node's pins, the made pitch target, the text's lengths after the average, each refusal by its words (TOFIX251 251.20b) =====
add_executable(test_speech_pitch_compile tests/test_speech_pitch_compile.cpp)
target_link_libraries(test_speech_pitch_compile PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_speech_pitch_compile PRIVATE /STACK:4194304)
endif()
add_test(NAME speech_pitch_compile COMMAND test_speech_pitch_compile)

# ===== Test: a graph that takes noise out of recordings at Compile: its parts on the pins the sounds leave by, the mask's frames, the losses' settings, each refusal by its words (TOFIX251 251.21d) =====
add_executable(test_noise_removal_compile tests/test_noise_removal_compile.cpp)
target_link_libraries(test_noise_removal_compile PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_noise_removal_compile PRIVATE /STACK:4194304)
endif()
add_test(NAME noise_removal_compile COMMAND test_noise_removal_compile)

# ===== Test: two encoders that learn matching pairs at Compile: the right graph in both forms, each refusal and warning by its words, what the compiled graph says (TOFIX222) =====
add_executable(test_graph_compiler_matching_pairs tests/test_graph_compiler_matching_pairs.cpp)
target_link_libraries(test_graph_compiler_matching_pairs PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_graph_compiler_matching_pairs PRIVATE /STACK:4194304)
endif()
add_test(NAME graph_compiler_matching_pairs COMMAND test_graph_compiler_matching_pairs)

# ===== Test: the Data Loader's settings held against the data at Compile: each error, warning and note by its words (TOFIX222) =====
add_executable(test_loader_settings_compile tests/test_loader_settings_compile.cpp)
target_link_libraries(test_loader_settings_compile PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_loader_settings_compile PRIVATE /STACK:4194304)
endif()
add_test(NAME loader_settings_compile COMMAND test_loader_settings_compile)

# ===== Test: a sound of any length through a model in pieces that fade into each other (TOFIX251 251.21d) =====
add_executable(test_sound_pieces tests/test_sound_pieces.cpp)
target_link_libraries(test_sound_pieces PRIVATE cyxwiz-training-core)
add_test(NAME sound_pieces COMMAND test_sound_pieces)

# ===== Test: the Length Regulator on the graph runtime: made lengths, padded frames, a Speak-shaped forward (TOFIX251 251.16) =====
add_executable(test_length_regulator_graph_training tests/test_length_regulator_graph_training.cpp)
target_include_directories(test_length_regulator_graph_training PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(test_length_regulator_graph_training PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_length_regulator_graph_training PRIVATE /STACK:4194304)
endif()
add_test(NAME length_regulator_graph_training COMMAND test_length_regulator_graph_training)

# ===== Test: Monotonic Alignment in the training step: the made target read after the forward, the aligner's lengths, Q3 on a synthetic corpus, A7 (TOFIX251 251.16a) =====
# Trains through the training executor: an oracle test (BeginTrainingOracleTest
# pins the run's device), registered per device in CYXWIZ_ORACLE_TESTS below.
add_executable(test_monotonic_alignment_training tests/test_monotonic_alignment_training.cpp)
target_link_libraries(test_monotonic_alignment_training PRIVATE cyxwiz-training-core cyxwiz-backend)
target_compile_features(test_monotonic_alignment_training PRIVATE cxx_std_20)
target_include_directories(test_monotonic_alignment_training PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_definitions(test_monotonic_alignment_training PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
set_target_properties(test_monotonic_alignment_training PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_monotonic_alignment_training PRIVATE /STACK:4194304)
endif()

# ===== Test: several losses in one graph at Compile, each refusal by its words (TOFIX251 251.15) =====
add_executable(test_graph_compiler_multi_loss tests/test_graph_compiler_multi_loss.cpp)
target_link_libraries(test_graph_compiler_multi_loss PRIVATE cyxwiz-training-core)
# The node registry is built inside the first Compile (as above).
if(MSVC)
    target_link_options(test_graph_compiler_multi_loss PRIVATE /STACK:4194304)
endif()
add_test(NAME graph_compiler_multi_loss COMMAND test_graph_compiler_multi_loss)

# ===== Test: the compiler reports extension nodes, never skips them (TOFIX125) =====
add_executable(test_extension_graph_compile tests/test_extension_graph_compile.cpp)
target_link_libraries(test_extension_graph_compile PRIVATE cyxwiz-training-core)

# Python node bundles: reading node.json without Python (TOFIX125 P4 step 4.1)
add_executable(test_python_node_bundle tests/test_python_node_bundle.cpp)
target_link_libraries(test_python_node_bundle PRIVATE cyxwiz-training-core)
add_test(NAME python_node_bundle COMMAND test_python_node_bundle)

# Python node bundle approvals per content hash (TOFIX125 P4 step 4.2, D6)
add_executable(test_python_node_approvals tests/test_python_node_approvals.cpp)
target_link_libraries(test_python_node_approvals PRIVATE cyxwiz-training-core)
add_test(NAME python_node_approvals COMMAND test_python_node_approvals)

# Python node bundles in the GUI: cards, approval, create from script (TOFIX125 P4 step 4.5)
add_executable(test_python_bundle_presentation
    tests/test_python_bundle_presentation.cpp
)
target_link_libraries(test_python_bundle_presentation PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_python_bundle_presentation PRIVATE cyxwiz-training-core)
add_test(NAME python_bundle_presentation COMMAND test_python_bundle_presentation)

# Python node provider: scan, approval, refresh (TOFIX125 P4 step 4.4). No Python needed.
add_executable(test_python_node_provider
    tests/test_python_node_provider.cpp
)
target_link_libraries(test_python_node_provider PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_python_node_provider PRIVATE cyxwiz-training-core)
target_compile_definitions(test_python_node_provider PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
if(CYXWIZ_HAS_PYTHON)
    # The factory as the Engine builds it; the test never starts Python.
    target_link_libraries(test_python_node_provider PRIVATE pybind11::embed)
    target_compile_definitions(test_python_node_provider PRIVATE CYXWIZ_HAS_PYTHON)
endif()
add_test(NAME python_node_provider COMMAND test_python_node_provider)

# Python nodes train through their bundle's factory (TOFIX125 P4 step 4.3).
# Starts its own interpreter: the Python the build uses, pycyxwiz as built.
if(CYXWIZ_HAS_PYTHON AND TARGET pycyxwiz AND Python3_EXECUTABLE)
    add_executable(test_python_node_training
        tests/test_python_node_training.cpp
    )
    target_link_libraries(test_python_node_training PRIVATE cyxwiz-engine-lib)
    target_link_libraries(test_python_node_training PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui
                          pybind11::embed)
    target_compile_definitions(test_python_node_training PRIVATE
        CYXWIZ_HAS_PYTHON
        CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
        CYXWIZ_TEST_PYTHONHOME="${CYXWIZ_TEST_PYTHON_HOME}"
        CYXWIZ_TEST_EXE_DIR="$<TARGET_FILE_DIR:test_python_node_training>"
        CYXWIZ_TEST_PYCYXWIZ_DIR="$<TARGET_FILE_DIR:pycyxwiz>")
    add_dependencies(test_python_node_training pycyxwiz activation_nodes)
    add_test(NAME python_node_training COMMAND test_python_node_training)

    # A task's Python terms: the same steps as the rewards in C++, a run that
    # trains on one, the mistakes that stop it (TOFIX258 S2).
    add_executable(test_python_task_terms
        tests/test_python_task_terms.cpp
    )
    target_link_libraries(test_python_task_terms PRIVATE cyxwiz-engine-lib)
    target_link_libraries(test_python_task_terms PRIVATE cyxwiz-training-core cyxwiz-plugin-host imgui::imgui
                          pybind11::embed)
    target_include_directories(test_python_task_terms PRIVATE ${CMAKE_SOURCE_DIR}/cyxwiz-backend/src)
    target_compile_definitions(test_python_task_terms PRIVATE
        CYXWIZ_HAS_PYTHON
        CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
        CYXWIZ_TEST_PYTHONHOME="${CYXWIZ_TEST_PYTHON_HOME}"
        CYXWIZ_TEST_EXE_DIR="$<TARGET_FILE_DIR:test_python_task_terms>"
        CYXWIZ_TEST_PYCYXWIZ_DIR="$<TARGET_FILE_DIR:pycyxwiz>")
    if(MSVC)
        target_link_options(test_python_task_terms PRIVATE /STACK:4194304)
    endif()
    add_dependencies(test_python_task_terms pycyxwiz)
    add_test(NAME python_task_terms COMMAND test_python_task_terms)

    # The SDK's Python example layers trained from a Data Input (TOFIX125).
    add_executable(test_python_builtin_layers
        tests/test_python_builtin_layers.cpp
    )
    target_link_libraries(test_python_builtin_layers PRIVATE cyxwiz-engine-lib)
    target_link_libraries(test_python_builtin_layers PRIVATE cyxwiz-training-core pybind11::embed)
    target_compile_definitions(test_python_builtin_layers PRIVATE
        CYXWIZ_HAS_PYTHON
        CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
        CYXWIZ_TEST_PYTHONHOME="${CYXWIZ_TEST_PYTHON_HOME}"
        CYXWIZ_TEST_EXE_DIR="$<TARGET_FILE_DIR:test_python_builtin_layers>"
        CYXWIZ_TEST_PYCYXWIZ_DIR="$<TARGET_FILE_DIR:pycyxwiz>")
    add_dependencies(test_python_builtin_layers pycyxwiz)
    add_test(NAME python_builtin_layers COMMAND test_python_builtin_layers)

    # A running interpreter moves to another project's venv in place
    # (TOFIX125 walk). Starts its own interpreter: the Python the build uses.
    add_executable(test_python_environment_switch
        tests/test_python_environment_switch.cpp
    )
    target_link_libraries(test_python_environment_switch PRIVATE cyxwiz-engine-lib)
    target_link_libraries(test_python_environment_switch PRIVATE pybind11::embed)
    target_compile_definitions(test_python_environment_switch PRIVATE
        CYXWIZ_HAS_PYTHON
        CYXWIZ_TEST_PYTHONHOME="${CYXWIZ_TEST_PYTHON_HOME}")
    add_test(NAME python_environment_switch COMMAND test_python_environment_switch)

    add_executable(test_script_device tests/test_script_device.cpp)
    target_link_libraries(test_script_device PRIVATE cyxwiz-engine-lib cyxwiz-training-core pybind11::embed)
    target_compile_definitions(test_script_device PRIVATE
        CYXWIZ_HAS_PYTHON
        CYXWIZ_TEST_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}"
        CYXWIZ_TEST_EXE_DIR="$<TARGET_FILE_DIR:test_script_device>"
        CYXWIZ_TEST_PYCYXWIZ_DIR="$<TARGET_FILE_DIR:pycyxwiz>")
    add_dependencies(test_script_device pycyxwiz)
    add_test(NAME script_device COMMAND test_script_device)

    # An installed Engine's Python and the Pythons it starts keep bytecode in
    # the user's cache folder, never beside the .py files (the base is read-only).
    add_executable(test_python_pycache_prefix tests/test_python_pycache_prefix.cpp)
    target_link_libraries(test_python_pycache_prefix PRIVATE pybind11::embed)
    target_compile_definitions(test_python_pycache_prefix PRIVATE
        CYXWIZ_HAS_PYTHON
        CYXWIZ_TEST_PYTHONHOME="${CYXWIZ_TEST_PYTHON_HOME}"
        CYXWIZ_TEST_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
    add_test(NAME python_pycache_prefix COMMAND test_python_pycache_prefix)

    # Cost of a Python node against the C++ plugin's (Part C9). Not a test.
    add_executable(bench_python_node_cost
        tests/bench_python_node_cost.cpp
    )
    target_link_libraries(bench_python_node_cost PRIVATE cyxwiz-engine-lib)
    target_link_libraries(bench_python_node_cost PRIVATE
        cyxwiz-training-core cyxwiz-plugin-host imgui::imgui pybind11::embed)
    target_compile_definitions(bench_python_node_cost PRIVATE
        CYXWIZ_HAS_PYTHON
        CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
        CYXWIZ_TEST_PYTHONHOME="${CYXWIZ_TEST_PYTHON_HOME}"
        CYXWIZ_TEST_EXE_DIR="$<TARGET_FILE_DIR:bench_python_node_cost>"
        CYXWIZ_TEST_PYCYXWIZ_DIR="$<TARGET_FILE_DIR:pycyxwiz>")
    add_dependencies(bench_python_node_cost pycyxwiz activation_nodes)
endif()

# ===== Test: Engine vs Server Node training parity (TOFIX118 P2 slice 4) =====
# The Engine path (launcher preparation + MainWindow's dispatch + TrainingManager)
# and the node path (RunGraphTrainingJob) train the same graph, data and seed.
# Train's whole path in one process comes from cyxwiz-engine-lib, the
# dispatch and the Training Dashboard included: a test compiles no Engine
# source itself (a second copy, built with other definitions, beside the
# library's would be a duplicate-symbol hazard).
function(configure_train_path_test target_name)
    target_link_libraries(${target_name} PRIVATE duckdb Parquet::parquet_shared)
    target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${Stb_INCLUDE_DIR})
    target_link_libraries(${target_name} PRIVATE cyxwiz-implot3d cyxwiz-training-core imgui::imgui implot::implot)
    target_compile_definitions(${target_name} PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    set_target_properties(${target_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endfunction()
add_executable(test_engine_node_parity tests/test_engine_node_parity.cpp)
target_link_libraries(test_engine_node_parity PRIVATE cyxwiz-engine-lib)
configure_train_path_test(test_engine_node_parity)
# A search trial trains from Train's recipe like Train (TOFIX178 trial runner).
add_executable(test_trial_runner tests/test_trial_runner.cpp)
target_link_libraries(test_trial_runner PRIVATE cyxwiz-engine-lib)
configure_train_path_test(test_trial_runner)
# Hyperparameter search logic: strategies, failures, Bayesian, CSV (TOFIX178 T3).
add_executable(test_hyperparam_search tests/test_hyperparam_search.cpp)
target_link_libraries(test_hyperparam_search PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_hyperparam_search)
set_target_properties(test_hyperparam_search PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME hyperparam_search COMMAND test_hyperparam_search)

add_executable(test_hyperparam_search_presentation tests/test_hyperparam_search_presentation.cpp)
target_link_libraries(test_hyperparam_search_presentation PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_hyperparam_search_presentation)
set_target_properties(test_hyperparam_search_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME hyperparam_search_presentation COMMAND test_hyperparam_search_presentation)

# Neural Architecture Search's presentation (TOFIX178 T4 H2).
add_executable(test_nas_presentation tests/test_nas_presentation.cpp)
target_link_libraries(test_nas_presentation PRIVATE cyxwiz-engine-lib)
configure_training_executor_harness(test_nas_presentation)
set_target_properties(test_nas_presentation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME nas_presentation COMMAND test_nas_presentation)

# ===== Tool: training throughput profile (TOFIX118 P8) =====
add_executable(cyxwiz-training-profile tests/tool_training_profile.cpp)
target_link_libraries(cyxwiz-training-profile PRIVATE cyxwiz-training-core)
set_target_properties(cyxwiz-training-profile PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# ===== Test: remote jobs ship whole dataset files (TOFIX118 P2) =====
add_executable(test_dataset_file_server
    tests/test_dataset_file_server.cpp
)
target_link_libraries(test_dataset_file_server PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_dataset_file_server PRIVATE cyxwiz-training-core cyxwiz-protocol)
target_compile_definitions(test_dataset_file_server PRIVATE
    CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")

# The Engine's side of a CyxCloud dataset in a remote job (TOFIX164 slice 4a):
# one access token per dataset, into the job, with the gateway address; a
# fake gateway DataStreamService answers in-process.
add_executable(test_cloud_job_datasets
    tests/test_cloud_job_datasets.cpp
)
target_link_libraries(test_cloud_job_datasets PRIVATE cyxwiz-engine-lib)
target_link_libraries(test_cloud_job_datasets PRIVATE cyxwiz-training-core cyxwiz-protocol)
add_test(NAME test_cloud_job_datasets COMMAND test_cloud_job_datasets)
target_compile_definitions(test_graph_training_job PRIVATE
    CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")

set_source_files_properties(src/gui/dialogs/about_dialog.cpp PROPERTIES COMPILE_DEFINITIONS "CYXWIZ_GIT_COMMIT=\"${CYXWIZ_GIT_COMMIT}\"")

# Vendored sources stay as upstream wrote them: their warnings are not ours to
# fix (TOFIX187), with any compiler. MSVC warned 17 times in tweetnacl.c on a
# clean build; its warnings are named (/w would override /W4, itself a warning).
if(MSVC)
    set_property(SOURCE src/plugin/security/tweetnacl.c
        APPEND PROPERTY COMPILE_OPTIONS /wd4018 /wd4132 /wd4146 /wd4244 /wd4245 /wd4295)
else()
    set_property(SOURCE external/ImGuiColorTextEdit/TextEditor.cpp src/plugin/security/tweetnacl.c
        APPEND PROPERTY COMPILE_OPTIONS "-w")
endif()

# ===== Oracle tests (Engine 2.0 core Phase 1, TOFIX228) =====
# The tests that compare the Engine with PyTorch (or another reference) and
# the training contracts they rest on. Each one starts with
# tests/oracle/oracle_test.h (BeginOracleTest / BeginTrainingOracleTest): it
# prints the commit it was built from (cyxwiz-build-info) and runs on exactly
# the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for. Run them all from the
# build folder with: ctest -C Release -L oracle (one device: -L oracle -L cpu).
include(${CMAKE_SOURCE_DIR}/cmake/CyxWizBuildInfo.cmake)
set(CYXWIZ_ORACLE_TESTS
    test_oracle_train
    test_oracle_data
    test_oracle_resume
    test_oracle_audio_dsp
    test_oracle_audio_synthesis
    test_oracle_audio_room
    test_oracle_audio_kaldi
    test_oracle_audio_measures
    test_oracle_audio_activity
    test_oracle_audio_level
    test_oracle_apply_mask
    test_oracle_sound_losses
    test_oracle_speaker_layers
    test_oracle_matching_pairs
    test_oracle_pair_verification
    test_oracle_row_search
    test_oracle_audio_pitch
    test_oracle_audio_pitch_digits
    test_computation_truth_batchnorm1d
    test_computation_truth_classic_ml
    test_computation_truth_clustering
    test_computation_truth_cross_validation
    test_cross_validation_refit
    test_cross_validation_folds
    test_cross_validation_time_to_event
    test_cross_validation_cox_model
    test_cross_validation_model_steps
    test_cross_validation_all_rows
    test_combine_predictions
    test_gradient_boosting_time_to_event
    test_computation_truth_data_transform
    test_computation_truth_dimensionality_reduction
    test_computation_truth_gradient_clipping
    test_computation_truth_linear_algebra
    test_computation_truth_optimization
    test_computation_truth_optimizer_trajectory
    test_computation_truth_ppo
    test_computation_truth_recurrent
    test_computation_truth_recurrent_states
    test_computation_truth_recurrent_dropout
    test_computation_truth_attention_padding
    test_computation_truth_sequence_pool
    test_computation_truth_length_regulator
    test_computation_truth_duration_average
    test_computation_truth_monotonic_alignment
    test_computation_truth_time_to_event
    test_computation_truth_sequence_windows
    test_computation_truth_sequence_batchnorm
    test_computation_truth_roc_pr
    test_computation_truth_signal
    test_computation_truth_spatial_layers
    test_computation_truth_statistical_tests
    test_computation_truth_text
    test_computation_truth_text_vectorizers
    test_computation_truth_tfidf_loss
    test_computation_truth_time_series
    test_computation_truth_transformer_primitives
    test_computation_truth_utilities
    test_computation_truth_vec_normalize
    test_computation_truth_word_embeddings
    test_device_random
    test_transformer_constructor
    test_transformer_dropout
    test_fused_adam
    test_fused_mlp
    test_dense_chains
    test_image_transforms
    test_arrow_batcher_resident
    test_arrow_batcher_chunking
    test_branch_graph_training
    test_cnn_graph_training
    test_conv1d_graph_training
    test_conv1d_branches
    test_conv3d_training
    test_cross_attention_graph_training
    test_linear_attention_training
    test_metric_graph_training
    test_training_health
    test_regularization_node_training
    test_studio_update_capture
    test_studio_rolling_capture
    test_scheduler_node_training
    test_engine_node_parity
    test_graph_training_job
    test_gradient_window
    test_masked_regression_training
    test_monotonic_alignment_training
    test_run_resolver
    test_prefetch_batcher_forwarding
    test_modality_batcher_drop_last
    test_audio_ingress
    test_audio_manifest
    test_sound_index
    test_sound_profile
    test_samples_of_a_graph
    test_paired_speech_source
    test_loader_settings
    test_data_types
    test_dashboard_samples
    test_data_parts
    test_part_reader
    test_picture_reader
    test_sound_reader
    test_column_check
    test_pins_batcher
    test_pins_training
    test_picture_pins
    test_input_as_answer
    test_tested_rows
    test_row_errors_view
    test_data_columns_presentation
    test_table_head
    test_data_input_dialog
    test_data_loader_presentation
    test_batch_preview
    test_data_loader_dialog
    test_row_order
    test_media_loader
    test_table_loader
    test_sounds_beside_texts
    test_sound_batches_recorded
    test_speech_training
    test_matching_pairs_training
    test_matching_pairs_model
    test_speak_model
    test_speak_session
    test_speech_conv_training
    test_speech_pitch_training
    test_tiny_tts_example
    test_tiny_tts_pitch_example
    test_noise_removal_example
    test_matching_pairs_example
    test_pictures_and_texts_example
    test_odd_readings_example
    test_sound_presentation
    test_audio_training
    test_speaker_graph_compile
    test_speaker_graph_training
    test_sound_model_without_data
    test_audio_clip_policy
    test_audio_normalize
    test_audio_deltas
    test_audio_feature_options
    test_audio_voice_activity
    test_even_level
    test_media_row_filter
    test_recipe_presentation
    test_audio_augmentation_recordings
    test_noise_removal_training
    test_clean_model
    test_clean_session
    test_compare_session
    test_audio_preparation
    test_prepared_audio_set
    test_audio_wired_roles
    test_class_weights
    test_role_transform
    test_normalize_from_checkpoint
    test_run_test_trained_labels
    test_run_ends
    test_sequence_ignore_index
    test_one_batch_type
    test_token_lengths
    test_sparse_feature_dataset_batcher
    test_sparse_training_executor
    test_training_checkpoint
    test_training_batcher_setup
    test_training_executor_arrow_parquet
    test_training_executor_one_entry
    test_grouped_split
    test_table_package
)

# The tests that use no ArrayFire device (BeginHostOracleTest), and
# test_table_package, which takes the CPU device itself, as the export does:
# one ctest entry, labelled cpu and host.
set(CYXWIZ_ORACLE_HOST_TESTS
    test_computation_truth_text
    test_gradient_boosting_time_to_event
    test_grouped_split
    test_computation_truth_utilities
    test_computation_truth_vec_normalize
    test_table_package
)

# The devices every other oracle test is registered for. CPU by default (the
# per-push job has no GPU); a machine with GPUs adds them, e.g.
# -DCYXWIZ_ORACLE_DEVICES="cpu;cuda;opencl", and runs one device with
# ctest -L oracle -L cuda.
set(CYXWIZ_ORACLE_DEVICES "cpu" CACHE STRING
    "Devices the oracle tests are registered for (cpu, cuda, opencl, oneapi)")
foreach(_oracle_device IN LISTS CYXWIZ_ORACLE_DEVICES)
    if(NOT _oracle_device MATCHES "^(cpu|cuda|opencl|oneapi)$")
        message(FATAL_ERROR "CYXWIZ_ORACLE_DEVICES: unknown device '${_oracle_device}' (cpu, cuda, opencl or oneapi)")
    endif()
endforeach()

# Links the commit, passes the source root (tests read examples/ and fixtures
# from it, not from the working directory: ORA-10) and registers one ctest
# entry per device: oracle_<test>_<device>, labels "oracle;<device>", with
# CYXWIZ_TEST_ARRAYFIRE_BACKEND set to that device. GPU entries take the gpu
# lock, so a parallel ctest runs one GPU test at a time, whatever its device
# (two backends can share one card), and the entries of one test run one at a
# time, because they share its scratch folder.
function(cyxwiz_oracle_test target)
    target_link_libraries(${target} PRIVATE cyxwiz-build-info)
    get_target_property(_defs ${target} COMPILE_DEFINITIONS)
    if(NOT _defs MATCHES "CYXWIZ_SOURCE_ROOT")
        target_compile_definitions(${target} PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    endif()

    string(REGEX REPLACE "^test_" "" _short "${target}")
    if(target IN_LIST CYXWIZ_ORACLE_HOST_TESTS)
        add_test(NAME oracle_${_short} COMMAND ${target})
        set_tests_properties(oracle_${_short} PROPERTIES LABELS "oracle;cpu;host")
        return()
    endif()

    foreach(_device IN LISTS CYXWIZ_ORACLE_DEVICES)
        set(_args)
        if(target STREQUAL "test_transformer_dropout")
            # Its device is an argument, and it writes the cases the PyTorch
            # driver (verify_transformer_dropout.py) compares; no oneAPI path.
            if(_device STREQUAL "oneapi")
                continue()
            endif()
            set(_args ${_device} "${CMAKE_BINARY_DIR}/oracle/transformer_dropout_${_device}.json")
        endif()
        set(_name oracle_${_short}_${_device})
        add_test(NAME ${_name} COMMAND ${target} ${_args})
        set_tests_properties(${_name} PROPERTIES
            LABELS "oracle;${_device}"
            ENVIRONMENT "CYXWIZ_TEST_ARRAYFIRE_BACKEND=${_device}")
        # One device at a time for one test: its scratch folder has one name
        set(_locks oracle_${_short})
        if(NOT _device STREQUAL "cpu")
            list(APPEND _locks gpu)
        endif()
        set_property(TEST ${_name} PROPERTY RESOURCE_LOCK ${_locks})
    endforeach()
endfunction()

file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/oracle")
# Builds only the oracle tests (and what they need): the per-push job
# (.github/workflows/oracle-cpu.yml) builds this, not the whole Engine.
add_custom_target(cyxwiz-oracle-tests)
# The standalone LM evaluator includes the raw Arrow prompt, chosen and
# rejected path. Generation checks sampling parity and preview cancellation.
add_test(NAME CausalLMTesting COMMAND test_causal_lm_testing)
add_test(NAME LanguageModelGenerationCPU COMMAND test_language_model_generation cpu)
add_dependencies(cyxwiz-oracle-tests
    test_language_graph test_language_ppo test_grpo test_language_rollout test_human_feedback
    test_training_flow_presentation test_nodes_panel_presentation test_node_type_numbers test_compiled_node_presentation
    test_preference_presentation test_preference_step test_sequence_batch_padding
    test_causal_lm_testing test_language_model_generation)
set_tests_properties(
    LanguageGraph LanguagePPO LanguageGRPO LanguageRollout HumanFeedback
    training_flow_presentation test_nodes_panel_presentation test_node_type_numbers compiled_node_presentation
    PreferencePresentation PreferenceStep SequenceBatchPadding
    CausalLMTesting LanguageModelGenerationCPU PROPERTIES
    LABELS "oracle;cpu" ENVIRONMENT "CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu")
foreach(_oracle_test IN LISTS CYXWIZ_ORACLE_TESTS)
    if(NOT TARGET ${_oracle_test})
        message(FATAL_ERROR "CYXWIZ_ORACLE_TESTS names ${_oracle_test}, which is not a target")
    endif()
    cyxwiz_oracle_test(${_oracle_test})
    add_dependencies(cyxwiz-oracle-tests ${_oracle_test})
endforeach()
# The command cyxwiz-engine --export-package, as a user runs it, on the example
# with two tables. It needs the built Engine, which the per-push oracle job does
# not build, so it has no oracle label.
add_test(NAME export_package_command
    COMMAND ${CMAKE_COMMAND}
        "-DENGINE=$<TARGET_FILE:cyxwiz-engine>"
        "-DEXAMPLE=${CMAKE_SOURCE_DIR}/examples/cyxgraph/time_to_event"
        "-DWORK=${CMAKE_BINARY_DIR}/export_package_command"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/table_package/export_package_command.cmake")
# The second half of test_table_package: every package it wrote, run by its own
# programs in this Python. A package missing there fails the test. The package
# the command wrote is run the same way.
set(CYXWIZ_PACKAGE_PYTHON "" CACHE FILEPATH
    "Python 3.10 or later with duckdb, pyarrow and numpy, for the comparison of exported table packages")
if(CYXWIZ_PACKAGE_PYTHON)
    add_test(NAME oracle_table_package_python
        COMMAND "${CYXWIZ_PACKAGE_PYTHON}" -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/table_package/check_table_package.py"
                "${CMAKE_BINARY_DIR}/oracle/table_package")
    set_tests_properties(oracle_table_package PROPERTIES FIXTURES_SETUP table_package_cases)
    set_tests_properties(oracle_table_package_python PROPERTIES
        LABELS "oracle;cpu;host"
        FIXTURES_REQUIRED table_package_cases)
    add_test(NAME export_package_command_python
        COMMAND "${CYXWIZ_PACKAGE_PYTHON}" -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/table_package/check_table_package.py"
                "${CMAKE_BINARY_DIR}/oracle/table_package" example_two_tables
                "${CMAKE_BINARY_DIR}/export_package_command/package")
    set_tests_properties(export_package_command PROPERTIES FIXTURES_SETUP exported_package)
    set_tests_properties(export_package_command_python PROPERTIES
        FIXTURES_REQUIRED "table_package_cases;exported_package")
else()
    message(STATUS "CYXWIZ_PACKAGE_PYTHON is not set: exported table packages are written by the tests, "
        "and their own programs' answers are not compared")
endif()
# The oracle's own checks (Python only, no torch): every public component has
# an oracle row whose evidence exists (ORA-09), and every committed fixture
# matches the generator that wrote it. The interpreter is found here too when
# Python scripting is off (the per-push job).
if(NOT Python3_EXECUTABLE)
    find_package(Python3 COMPONENTS Interpreter QUIET)
endif()
if(Python3_EXECUTABLE)
    add_test(NAME oracle_coverage
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_oracle_coverage.py" "${CMAKE_SOURCE_DIR}")
    add_test(NAME oracle_fixture_manifest
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/checks/check_oracle_fixtures.py" "${CMAKE_SOURCE_DIR}")
    # The nightly's compute path record and its --merge matrix, from fixtures
    add_test(NAME oracle_nightly_compute_record
        COMMAND "${Python3_EXECUTABLE}" -m unittest scripts.oracle.test_nightly_oracle
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set_tests_properties(oracle_coverage oracle_fixture_manifest oracle_nightly_compute_record
        PROPERTIES LABELS "oracle;cpu;host")
else()
    message(WARNING "No Python interpreter: the oracle coverage and fixture checks are not registered")
endif()
# Provider routes (TOFIX232): its stub providers serve the CPU platform, so
# one cpu entry whatever CYXWIZ_ORACLE_DEVICES lists.
target_link_libraries(test_provider_route PRIVATE cyxwiz-build-info)
target_compile_definitions(test_provider_route PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
add_test(NAME oracle_provider_route_cpu COMMAND test_provider_route)
set_tests_properties(oracle_provider_route_cpu PROPERTIES
    LABELS "oracle;cpu"
    ENVIRONMENT "CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu")
add_dependencies(cyxwiz-oracle-tests test_provider_route)
# The RL provider calls (TOFIX233 B): a stub provider on the CPU platform, as above.
target_link_libraries(test_rl_provider_dispatch PRIVATE cyxwiz-build-info)
add_test(NAME oracle_rl_provider_dispatch_cpu COMMAND test_rl_provider_dispatch)
set_tests_properties(oracle_rl_provider_dispatch_cpu PROPERTIES
    LABELS "oracle;cpu"
    ENVIRONMENT "CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu")
add_dependencies(cyxwiz-oracle-tests test_rl_provider_dispatch)
# Not an oracle test: built here so the per-push Linux job can run it beside
# its check that our binaries export no spdlog.
add_dependencies(cyxwiz-oracle-tests test_backend_host_logger)
foreach(_oracle_test IN LISTS CYXWIZ_ORACLE_HOST_TESTS)
    if(NOT _oracle_test IN_LIST CYXWIZ_ORACLE_TESTS)
        message(FATAL_ERROR "CYXWIZ_ORACLE_HOST_TESTS names ${_oracle_test}, which is not in CYXWIZ_ORACLE_TESTS")
    endif()
endforeach()

# Tests write their run records (training traces, crash envelopes, Studio
# Debugger runs) under the build tree, never into the user's own debug-run
# folder (CYXWIZ_DEBUG_RUN_ROOT, core/debug_run_paths.h).
get_property(_cyxwiz_engine_tests DIRECTORY PROPERTY TESTS)
if(_cyxwiz_engine_tests)
    set_property(TEST ${_cyxwiz_engine_tests} APPEND PROPERTY ENVIRONMENT
        "CYXWIZ_DEBUG_RUN_ROOT=${CMAKE_BINARY_DIR}/test_debug_runs")
endif()

# Test executables of this folder use a scratch user folder (cmake/CyxWizTestScratchUserFolders.cmake)
# and obey the test device switch (cmake/CyxWizTestDeviceSwitch.cmake).
cyxwiz_scratch_user_folders_for_tests()
cyxwiz_test_device_switch_for_tests()
