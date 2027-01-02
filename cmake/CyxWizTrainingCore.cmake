# The GUI-free compile-and-train path shared by every host (TOFIX118 P2).
#
# cyxwiz-training-hooks: the plugin training-hook manager and extension node
# registry, shared by the plugin SDK and the core (linked once per exe).
# cyxwiz-training-core: graph loader and compiler, launch preparation, model
# builder, training/test executors, Arrow/Parquet/sequence/sparse batchers,
# checkpoints, trace, route qualification, the training recipes with the run
# resolver that picks one, and the headless graph training job.
#
# Included by the Engine and the Server Node (whichever is configured first
# defines the targets).

set(_cyxwiz_engine_src "${CMAKE_SOURCE_DIR}/cyxwiz-engine/src")

# Precompiled header (build speed): standard and third-party headers that
# most engine sources include and that rarely change. C sources in a target
# are left alone. cyxwiz_enable_pch(target [extra headers...]).
set(CYXWIZ_PCH_HEADERS
    "$<$<COMPILE_LANGUAGE:CXX>:<string>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<vector>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<algorithm>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<memory>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<cmath>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<cstdint>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<filesystem>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<map>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<sstream>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<functional>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<utility>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<fstream>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<chrono>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<mutex>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<optional>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<thread>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<atomic>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<stdexcept>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<limits>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<set>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<array>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<unordered_map>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<string_view>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<spdlog/spdlog.h>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<nlohmann/json.hpp>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<arrow/api.h>>"
)
function(cyxwiz_enable_pch target)
    target_precompile_headers(${target} PRIVATE ${CYXWIZ_PCH_HEADERS} ${ARGN})
endfunction()

if(TARGET cyxwiz-training-core)
    return()
endif()

find_package(spdlog CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(Arrow CONFIG REQUIRED)
find_package(Parquet CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)

# The macOS vcpkg triplet builds Arrow and Parquet statically. Keep the
# training-core link contract portable by providing the shared-target names
# when only static targets are available. This module is the canonical owner
# of Arrow/Parquet discovery because both the Engine and Server Node include it.
if(NOT TARGET Arrow::arrow_shared AND TARGET Arrow::arrow_static)
    add_library(Arrow::arrow_shared ALIAS Arrow::arrow_static)
endif()
if(NOT TARGET Parquet::parquet_shared AND TARGET Parquet::parquet_static)
    add_library(Parquet::parquet_shared ALIAS Parquet::parquet_static)
endif()

# Definitions only: node_metadata_registry lists data-convert formats by the
# same flags as the Engine (the adapters stay in their own targets).
find_package(OpenXLSX CONFIG QUIET)
find_package(HighFive CONFIG QUIET)

add_library(cyxwiz-training-hooks STATIC
    ${_cyxwiz_engine_src}/plugin/registries/plugin_training_hook_manager.cpp
    ${_cyxwiz_engine_src}/core/extension_node_registry.cpp
    ${_cyxwiz_engine_src}/core/python_node_bundle.cpp
    ${_cyxwiz_engine_src}/core/python_node_approvals.cpp
    # The plugin host's environment batch runs a task's Python terms
    ${_cyxwiz_engine_src}/core/rl/task_document.cpp
    ${_cyxwiz_engine_src}/core/rl/engine_terms.cpp
    # Here, not in training-core: python_node_bundle hashes the bundle code, and
    # GNU ld resolves a static library only from the libraries after it.
    ${_cyxwiz_engine_src}/core/sha256_digest.cpp
    # A file one holder has at a time: the Engine's instance number, a training run's folder
    ${_cyxwiz_engine_src}/core/exclusive_file.cpp
    # The Engine's folder, for what ships beside it (core/user_folders.h).
    ${_cyxwiz_engine_src}/core/executable_directory.cpp
)
target_include_directories(cyxwiz-training-hooks PUBLIC ${_cyxwiz_engine_src})
target_link_libraries(cyxwiz-training-hooks PUBLIC spdlog::spdlog OpenSSL::Crypto)
set_target_properties(cyxwiz-training-hooks PROPERTIES CXX_STANDARD 20 POSITION_INDEPENDENT_CODE ON)
if(WIN32)
    target_compile_definitions(cyxwiz-training-hooks PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

# Hosts adapt their own datasets to IBatchers and install a dataset catalog
# (graph_compiler_dataset_hooks.h); RunGraphTrainingJob installs its own.
add_library(cyxwiz-training-core STATIC
    ${_cyxwiz_engine_src}/core/training_executor.cpp
    ${_cyxwiz_engine_src}/core/training_pass.cpp
    ${_cyxwiz_engine_src}/core/preference_step.cpp
    ${_cyxwiz_engine_src}/core/metric_accumulator.cpp
    ${_cyxwiz_engine_src}/core/run_execution_device.cpp
    ${_cyxwiz_engine_src}/core/optimizer_step.cpp
    ${_cyxwiz_engine_src}/core/compute_path_part.cpp
    ${_cyxwiz_engine_src}/core/rl/ppo_trainer.cpp
    ${_cyxwiz_engine_src}/core/rl/episode_terms.cpp
    ${_cyxwiz_engine_src}/core/rl/vec_normalize.cpp
    ${_cyxwiz_engine_src}/core/rl/replay_buffer.cpp
    ${_cyxwiz_engine_src}/core/rl/run_progress.cpp
    ${_cyxwiz_engine_src}/core/rl/rl_common.cpp
    ${_cyxwiz_engine_src}/core/rl/learner_networks.cpp
    ${_cyxwiz_engine_src}/core/fused_work_limit.cpp
    ${_cyxwiz_engine_src}/core/rl/off_policy_trainer.cpp
    ${_cyxwiz_engine_src}/core/rl/sac_trainer.cpp
    ${_cyxwiz_engine_src}/core/rl/td3_trainer.cpp
    ${_cyxwiz_engine_src}/core/rl/dqn_trainer.cpp
    ${_cyxwiz_engine_src}/core/rl/rl_reference.cpp
    ${_cyxwiz_engine_src}/core/rl_graph_presentation.cpp
    ${_cyxwiz_engine_src}/core/rl_check_presentation.cpp
    ${_cyxwiz_engine_src}/core/rl_rules_presentation.cpp
    ${_cyxwiz_engine_src}/core/rl_python_presentation.cpp
    ${_cyxwiz_engine_src}/core/rl_graph_task.cpp
    ${_cyxwiz_engine_src}/core/rl_task_presentation.cpp
    ${_cyxwiz_engine_src}/core/rl_graph_compile.cpp
    ${_cyxwiz_engine_src}/core/metric_learning_sampling.cpp
    ${_cyxwiz_engine_src}/core/metric_learning_evaluation.cpp
    ${_cyxwiz_engine_src}/core/metric_learning_metrics.cpp
    ${_cyxwiz_engine_src}/core/pair_scores.cpp
    ${_cyxwiz_engine_src}/core/training_generation_preview.cpp
    ${_cyxwiz_engine_src}/core/training_generation_preview_settings.cpp
    ${_cyxwiz_engine_src}/core/generation_preview_presentation.cpp
    ${_cyxwiz_engine_src}/core/language_model_generation.cpp
    ${_cyxwiz_engine_src}/core/training_scheduler_controller.cpp
    ${_cyxwiz_engine_src}/core/learning_rate_range_test.cpp
    ${_cyxwiz_engine_src}/core/training_health.cpp
    ${_cyxwiz_engine_src}/core/model_decision.cpp
    ${_cyxwiz_engine_src}/core/normalize_from_training.cpp
    ${_cyxwiz_engine_src}/core/model_input_normalization.cpp
    ${_cyxwiz_engine_src}/core/model_row_prediction.cpp
    ${_cyxwiz_engine_src}/core/feature_importance_inputs.cpp
    ${_cyxwiz_engine_src}/core/regression_target_transform.cpp
    ${_cyxwiz_engine_src}/core/preprocessing_state.cpp
    ${_cyxwiz_engine_src}/core/training_batcher_setup.cpp
    ${_cyxwiz_engine_src}/core/sparse_training_batcher_setup.cpp
    ${_cyxwiz_engine_src}/core/sparse_feature_dataset.cpp
    ${_cyxwiz_engine_src}/core/sparse_feature_dataset_batcher.cpp
    ${_cyxwiz_engine_src}/core/classification_decision.cpp
    ${_cyxwiz_engine_src}/core/arrow_dataset.cpp
    ${_cyxwiz_engine_src}/core/arrow_dataset_batcher.cpp
    ${_cyxwiz_engine_src}/core/row_order.cpp
    ${_cyxwiz_engine_src}/core/split_row_order.cpp
    ${_cyxwiz_engine_src}/core/table_row_facts.cpp
    ${_cyxwiz_engine_src}/core/batch_uploads.cpp
    ${_cyxwiz_engine_src}/core/token_lengths.cpp
    ${_cyxwiz_engine_src}/core/label_vocabulary.cpp
    ${_cyxwiz_engine_src}/core/label_policy.cpp
    ${_cyxwiz_engine_src}/core/class_part_counts.cpp
    ${_cyxwiz_engine_src}/core/role_transform.cpp
    ${_cyxwiz_engine_src}/core/model_builder.cpp
    ${_cyxwiz_engine_src}/core/model_memory_estimate.cpp
    ${_cyxwiz_engine_src}/core/layer_capture.cpp
    ${_cyxwiz_engine_src}/core/layer_capture_store.cpp
    ${_cyxwiz_engine_src}/core/studio_recording.cpp
    ${_cyxwiz_engine_src}/core/studio_live_debug.cpp
    ${_cyxwiz_engine_src}/core/rolling_capture.cpp
    ${_cyxwiz_engine_src}/core/rolling_store.cpp
    ${_cyxwiz_engine_src}/core/studio_health.cpp
    ${_cyxwiz_engine_src}/core/studio_health_presentation.cpp
    ${_cyxwiz_engine_src}/core/backward_history.cpp
    ${_cyxwiz_engine_src}/core/update_history.cpp
    ${_cyxwiz_engine_src}/core/update_capture.cpp
    ${_cyxwiz_engine_src}/core/guarded_extension_module.cpp
    ${_cyxwiz_engine_src}/core/stacked_metric_loss.cpp
    ${_cyxwiz_engine_src}/core/cox_loss.cpp
    ${_cyxwiz_engine_src}/core/concordance_index.cpp
    ${_cyxwiz_engine_src}/core/run_measure.cpp
    ${_cyxwiz_engine_src}/core/learned_numbers.cpp
    ${_cyxwiz_engine_src}/core/training_run_scores.cpp
    ${_cyxwiz_engine_src}/core/sound_gain.cpp
    ${_cyxwiz_engine_src}/core/cox_model.cpp
    ${_cyxwiz_engine_src}/core/concordance_collector.cpp
    ${_cyxwiz_engine_src}/core/pair_recall_collector.cpp
    ${_cyxwiz_engine_src}/core/time_to_event_target.cpp
    ${_cyxwiz_engine_src}/core/metric_learning_mining.cpp
    ${_cyxwiz_engine_src}/core/spatial_batch_layout.cpp
    ${_cyxwiz_engine_src}/core/spatial_sequential_head.cpp
    ${_cyxwiz_engine_src}/core/executable_model.cpp
    ${_cyxwiz_engine_src}/core/model_cut_contract.cpp
    ${_cyxwiz_engine_src}/core/model_state_layout.cpp
    ${_cyxwiz_engine_src}/core/round_update_codec.cpp
    ${_cyxwiz_engine_src}/core/round_training_session.cpp
    ${_cyxwiz_engine_src}/core/dense_chain_runner.cpp
    ${_cyxwiz_engine_src}/core/graph_executable_model.cpp
    ${_cyxwiz_engine_src}/core/parquet_backed_dataset.cpp
    ${_cyxwiz_engine_src}/core/cache_prune.cpp
    ${_cyxwiz_engine_src}/core/parquet_arrow_batcher.cpp
    ${_cyxwiz_engine_src}/core/dataset_base.cpp
    ${_cyxwiz_engine_src}/core/weight_file.cpp
    ${_cyxwiz_engine_src}/core/weight_match.cpp
    ${_cyxwiz_engine_src}/core/weight_start.cpp
    ${_cyxwiz_engine_src}/core/tensor_file.cpp
    ${_cyxwiz_engine_src}/core/checkpoint_tokenizer.cpp
    ${_cyxwiz_engine_src}/core/crash_run_recorder.cpp
    ${_cyxwiz_engine_src}/core/training_trace_collector.cpp
    ${_cyxwiz_engine_src}/core/compute_path_evidence.cpp
    ${_cyxwiz_engine_src}/core/route_qualification_snapshot.cpp
    ${_cyxwiz_engine_src}/core/runtime_log_store.cpp
    ${_cyxwiz_engine_src}/core/runtime_log_run_context.cpp
    ${_cyxwiz_engine_src}/core/runtime_log_category.cpp
    ${_cyxwiz_engine_src}/core/graph_compiler.cpp
    ${_cyxwiz_engine_src}/core/loader_settings.cpp
    ${_cyxwiz_engine_src}/core/loader_settings_compile.cpp
    ${_cyxwiz_engine_src}/core/run_limit.cpp
    ${_cyxwiz_engine_src}/core/largest_batch.cpp
    ${_cyxwiz_engine_src}/core/batch_size_try.cpp
    ${_cyxwiz_engine_src}/core/run_notes.cpp
    ${_cyxwiz_engine_src}/core/language_graph.cpp
    ${_cyxwiz_engine_src}/core/image_cv_steps.cpp
    ${_cyxwiz_engine_src}/core/sequence_fusion_presentation.cpp
    ${_cyxwiz_engine_src}/core/graph_compiler_dataset_hooks.cpp
    ${_cyxwiz_engine_src}/core/audio_augmentation.cpp
    ${_cyxwiz_engine_src}/core/audio_clip_policy.cpp
    ${_cyxwiz_engine_src}/core/media_row_filter.cpp
    ${_cyxwiz_engine_src}/core/paired_speech_text.cpp
    ${_cyxwiz_engine_src}/core/audio_shortest_clip.cpp
    ${_cyxwiz_engine_src}/core/sequence_paths.cpp
    ${_cyxwiz_engine_src}/core/audio_features.cpp
    ${_cyxwiz_engine_src}/core/audio_normalize.cpp
    ${_cyxwiz_engine_src}/core/matching_pairs.cpp
    ${_cyxwiz_engine_src}/core/matching_pairs_compile.cpp
    ${_cyxwiz_engine_src}/core/noise_removal.cpp
    ${_cyxwiz_engine_src}/core/noise_removal_compile.cpp
    ${_cyxwiz_engine_src}/core/audio_preparation.cpp
    ${_cyxwiz_engine_src}/core/mel_to_audio_compile.cpp
    ${_cyxwiz_engine_src}/core/model_graph_compile.cpp
    ${_cyxwiz_engine_src}/core/model_importer.cpp
    ${_cyxwiz_engine_src}/core/formats/cyxmodel_format.cpp
    ${_cyxwiz_engine_src}/core/formats/cyxmodel_archive.cpp
    ${_cyxwiz_engine_src}/core/loaded_model.cpp
    ${_cyxwiz_engine_src}/core/speak_plan.cpp
    ${_cyxwiz_engine_src}/core/speak_model.cpp
    ${_cyxwiz_engine_src}/core/pitch_statistics.cpp
    ${_cyxwiz_engine_src}/core/sound_pieces.cpp
    ${_cyxwiz_engine_src}/core/recording_steps.cpp  # done once to every whole recording: its silence out, its level evened
    ${_cyxwiz_engine_src}/core/clean_model.cpp
    ${_cyxwiz_engine_src}/core/fitted_step.cpp
    ${_cyxwiz_engine_src}/core/graph_node_factory.cpp
    # The pins of a Data Loader, which a graph loads with, and the readers of their types.
    ${_cyxwiz_engine_src}/core/data_types.cpp
    ${_cyxwiz_engine_src}/core/dataset_contract.cpp
    ${_cyxwiz_engine_src}/core/data_parts.cpp
    ${_cyxwiz_engine_src}/core/part_reader.cpp
    ${_cyxwiz_engine_src}/core/counted_list_reader.cpp
    # The run that reads a table by them.
    ${_cyxwiz_engine_src}/core/pins_batcher.cpp
    ${_cyxwiz_engine_src}/core/pins_compile.cpp
    ${_cyxwiz_engine_src}/core/sound_steps_compile.cpp
    ${_cyxwiz_engine_src}/core/input_as_answer.cpp
    ${_cyxwiz_engine_src}/core/run_pins.cpp
    ${_cyxwiz_engine_src}/core/paired_columns.cpp
    ${_cyxwiz_engine_src}/core/fitted_state_link.cpp
    ${_cyxwiz_engine_src}/core/fitted_state_presentation.cpp
    ${_cyxwiz_engine_src}/core/graph_document.cpp
    ${_cyxwiz_engine_src}/core/graph_fingerprint.cpp
    ${_cyxwiz_engine_src}/core/extension_node_document.cpp
    ${_cyxwiz_engine_src}/core/graph_training_prep.cpp
    ${_cyxwiz_engine_src}/core/graph_training_job.cpp
    # How a run reads its data, for the job above and the Engine's Train alike.
    ${_cyxwiz_engine_src}/core/run_resolver.cpp
    ${_cyxwiz_engine_src}/core/training_recipe.cpp
    ${_cyxwiz_engine_src}/core/compiled_graph_plan.cpp
    ${_cyxwiz_engine_src}/core/loss_prediction_form.cpp
    ${_cyxwiz_engine_src}/core/code_export.cpp
    ${_cyxwiz_engine_src}/core/graph_topology_utils.cpp
    ${_cyxwiz_engine_src}/core/held_training_input.cpp
    ${_cyxwiz_engine_src}/core/named_inputs.cpp
    ${_cyxwiz_engine_src}/core/new_node_graph_defaults.cpp
    ${_cyxwiz_engine_src}/core/node_metadata_registry.cpp
    ${_cyxwiz_engine_src}/core/parameter_visibility.cpp
    ${_cyxwiz_engine_src}/core/extension_node_metadata.cpp
    ${_cyxwiz_engine_src}/core/pipeline_runtime_capabilities.cpp
    ${_cyxwiz_engine_src}/core/sequence_arrow_batcher.cpp
    ${_cyxwiz_engine_src}/core/compute_runtime_config.cpp
    ${_cyxwiz_engine_src}/core/training_benchmark.cpp
    ${_cyxwiz_engine_src}/core/machine_capability.cpp
    ${_cyxwiz_engine_src}/core/graph_job_memory_probe.cpp
    ${_cyxwiz_engine_src}/core/training_checkpoint.cpp
    ${_cyxwiz_engine_src}/core/graph_run_identity.cpp
    ${_cyxwiz_engine_src}/core/checkpoint_manifest.cpp
    ${_cyxwiz_engine_src}/core/checkpoint_payload_io.cpp
)
target_include_directories(cyxwiz-training-core PUBLIC ${_cyxwiz_engine_src})
cyxwiz_enable_pch(cyxwiz-training-core)
target_link_libraries(cyxwiz-training-core PUBLIC
    Arrow::arrow_shared
    Parquet::parquet_shared
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-backend
    cyxwiz-training-hooks
    OpenSSL::Crypto
)
set_target_properties(cyxwiz-training-core PROPERTIES CXX_STANDARD 20)
if(WIN32)
    target_compile_definitions(cyxwiz-training-core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
if(TARGET OpenXLSX::OpenXLSX)
    target_compile_definitions(cyxwiz-training-core PRIVATE CYXWIZ_HAS_XLSX)
endif()
if(HighFive_FOUND)
    target_compile_definitions(cyxwiz-training-core PRIVATE CYXWIZ_HAS_HDF5)
endif()
