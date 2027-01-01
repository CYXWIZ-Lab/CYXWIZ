// Run test_training_manager_session <device> record <reader>, then "verify"
// in another process. The second invocation cannot reuse a retained recipe.
void TestReaderRestart(const std::filesystem::path& root, const std::string& kind, bool record) {
    namespace fs = std::filesystem;
    using namespace cyxwiz;
    using T = gui::NodeType;
    const auto folder = root / "checkpoints" / "reader-run";
    const auto milliseconds = [](auto start) {
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    };
    const bool large = kind == "sparse" && std::getenv("CYXWIZ_TEST_LARGE_CSR") != nullptr;
    const auto path = root / (kind == "sparse" ? "features.arrow" : "windows.parquet");
    StudioRestart attempt;
    auto& c = attempt.config;
    c = MakeConfig(folder.parent_path());
    c.dataset_name = c.dataset_roles.train.dataset_name = "reader";
    c.model_seed = 19;
    c.dataloader_seed = 57;
    c.optimizer_type = T::Adam;
    c.epochs = 3;
    c.drop_last = false;
    c.train_ratio = 1.f;
    c.val_ratio = 0.f;
    c.strict_execution = true;
    std::string error;
    const auto media = root / "media";
    auto& registry = DataRegistry::Instance();
    if (kind == "sparse") {
        if (record) {
            SparseFeatureDataset::Contents data;
            data.name = "reader";
            data.num_rows = 6;
            data.num_features = 4;
            data.row_offsets = {0,2,4,6,8,10,12};
            data.column_indices = {0,2,1,3,0,3,1,2,0,2,1,3};
            data.values = {1,.5f,1,.5f,.5f,1,.5f,1,.3f,1,.4f,1};
            data.feature_names = {"alpha","beta","delta","gamma"};
            std::vector<int32_t> labels{0,1,0,1,0,1};
            if (large) {
                constexpr int count = 16384;
                data.num_rows = count;
                for (int i=6;i<count;++i) {
                    data.row_offsets.push_back(2*i+2);
                    data.column_indices.push_back(i%2);
                    data.column_indices.push_back(2+i%2);
                    data.values.push_back(1.f);
                    data.values.push_back(static_cast<float>((i%57)+1)/58.f);
                    labels.push_back(i%2);
                }
            }
            data.labels = std::make_shared<arrow::ChunkedArray>(FinishIntArray(labels));
            data.label_name = "label";
            auto built = SparseFeatureDataset::Create(std::move(data));
            Check(built.ok() && SparseFeatureDatasetCache::SaveAtomically(**built, path.string()).ok(), "write CSR");
        }
        const auto loaded = SparseFeatureDatasetCache::Load(path.string());
        Check(loaded.ok() && registry.RegisterSparseFeatureDataset(*loaded), "load CSR");
        if (large) c.batch_size = 256;
        c.input_size = 4;
        c.input_shape = {4};
    } else if (kind == "sequence" || kind == "stream") {
        if (record) {
            arrow::StringBuilder ids, parts, texts;
            for (int i = 0; i < 8; ++i) {
                Check(ids.Append(std::to_string(i)).ok() && parts.Append("train").ok() &&
                    texts.Append(i % 2 ? "abcdx" : "xyza").ok(), "token source");
            }
            const auto table = arrow::Table::Make(arrow::schema({arrow::field("document_id",arrow::utf8()),
                arrow::field("split",arrow::utf8()),arrow::field("text",arrow::utf8())}),
                {ids.Finish().ValueOrDie(),parts.Finish().ValueOrDie(),texts.Finish().ValueOrDie()});
            TextTokenizerOperator op;
            const std::map<std::string,std::string> params{{"text_col","text"},{"document_id_col","document_id"},
                {"split_col","split"},{"output_mode","causal_windows"},{"tokenizer_type","3"},{"lowercase","false"},
                {"max_length","8"},{"min_word_freq","1"},{"max_vocab_size","260"},
                {"vocab_file",(root/"tokens.txt").string()},{"vocab_build_if_missing","true"}};
            Check(op.Configure(params,error), "tokenizer " + error);
            const auto windows = op.Apply(table);
            Check(windows.ok(), "create token windows " + windows.status().ToString());
            auto file = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
            auto options = parquet::ArrowWriterProperties::Builder().store_schema()->build();
            Check(parquet::arrow::WriteTable(**windows,arrow::default_memory_pool(),file,2,
                parquet::default_writer_properties(),options).ok() && file->Close().ok(), "save token windows");
        }
        if (kind == "stream") {
            auto stream = ParquetBackedDataset::Open(path.string(), "reader");
            Check(stream && stream->GetNumRowGroups() > 1, "streamed windows");
            registry.RegisterParquetBacked("reader", stream);
        } else {
            auto memory = ArrowDataset::FromParquet(path.string(),"reader");
            Check(memory && registry.RegisterArrowTable(memory->GetArrowTable(),"reader"),"load token windows");
        }
        c.input_size = 8;
        c.input_shape = {8};
        c.sequence_batch.enabled = true;
        c.sequence_batch.create_causal_lm_targets = true;
        c.sequence_batch.token_column = "token_ids";
        c.sequence_batch.sentence_id_column = "document_id";
        c.sequence_batch.max_sequence_length = 8;
        c.loss_params = {{"ignore_index","-100"},{"reduction","mean"}};
        CompiledLayer embedding, scores;
        embedding.type = T::Embedding;
        embedding.parameters = {{"num_embeddings","260"},{"embedding_dim","4"}};
        scores.type = T::TimeDistributed;
        scores.units = 260;
        scores.parameters["units"] = "260";
        c.layers = {embedding,scores};
        c.output_size = 260;
    } else {
        if (record) {
            for (int i = 0; i < 8; ++i) {
                auto part = media / (i % 2 ? "high" : "low");
                fs::create_directories(part);
                if (kind == "audio") {
                    test::WriteAudio(part / (std::to_string(i)+".wav"), test::kWav, 8000,
                                     test::Tone(800, i%2 ? 900.0 : 300.0, 8000));
                } else {
                    const cv::Mat image(8,8,CV_8UC3,cv::Scalar(20+i, 190-i, i%2 ? 20 : 200));
                    Check(cv::imwrite((part / (std::to_string(i)+".png")).string(), image), "write PNG");
                }
            }
        }
        if (kind == "audio") {
            DataRegistry::AudioDatasetEntry entry;
            entry.folder_path = media;
            entry.target_sr = 8000;
            entry.max_duration = .1f;
            LoadAudioManifest(entry);
            registry.RegisterAudioDataset("reader",entry);
            c.input_size = 800;
            c.input_shape = {800,1};
        } else {
            DataRegistry::ImageDatasetEntry entry;
            entry.folder_path = record ? media.generic_string() : media.string();
            entry.num_images = 8;
            entry.num_classes = 2;
            entry.class_names = {"high","low"};
            registry.RegisterImageDataset("reader",entry);
            c.image_preprocessing.target_width = c.image_preprocessing.target_height = 8;
            c.input_size = 192;
            c.input_shape = {8,8,3};
        }
        CompiledLayer flatten;
        flatten.type = T::Flatten;
        c.layers.insert(c.layers.begin(), flatten);
    }
    for (size_t i = 0; i < c.layers.size(); ++i) c.layers[i].node_id = static_cast<int>(i + 2);
    gui::BindRestartReaders(attempt, {}, {}, {});
    Check(attempt.recipe && attempt.recipe.replay_inputs.size() == 1, kind + " binding " + attempt.error);
    auto& id = attempt.identity;
    id.run_id = "reader-run";
    id.graph_json = "{\"fixture\":\"" + kind + "\"}";
    Sha256Hasher graph;
    Check(graph.Update(id.graph_json,error) && graph.Finish(id.graph_fingerprint,error),"graph identity");
    id.dataset_manifest_json = DataFilesManifestJson({{"reader",(kind == "image" || kind == "audio" ? media : path).string()}});
    const auto base = id;
    Check(!IdentifyReplayInputs(id,attempt.recipe,[]{ return true; }).empty() &&
          id.dataset_manifest_json == base.dataset_manifest_json, "cancel leaves source intact");
    if (record) {
        auto worker = attempt.recipe.make(c,c.batch_size,error);
        Check(bool(worker), "make " + error);
        worker->SetPreparedReaderCheck([&](RunIdentity& prepared) {
            const auto start = std::chrono::steady_clock::now();
            error = IdentifyReplayInputs(prepared,attempt.recipe);
            std::cout << "reader evidence ms=" << milliseconds(start) << " manifest bytes="
                      << prepared.dataset_manifest_json.size() << std::endl;
            Check(error.empty(), "identify " + error);
        });
        worker->SetRunFolder(folder);
        worker->EnableResumeCheckpoints(id,3);
        worker->Train(c.epochs,c.batch_size);
        const auto metrics = worker->GetMetrics();
        Check(metrics.is_complete && RunResumeCheckpoints(folder).size() == 3,
              kind + " checkpoints " + metrics.terminal_reason + " " + metrics.status_message);
        std::cout << kind << " saved three epochs. " << metrics.compute_path << std::endl;
        return;
    }
    fs::path from, target;
    for (const auto& point : RunResumeCheckpoints(folder)) {
        const auto summary = ReadCheckpointSummary(point,error);
        Check(summary.has_value(),error);
        if (summary->completed_epoch == 1) from = point;
        if (summary->completed_epoch == c.epochs) target = point;
    }
    Check(!from.empty() && !target.empty(), "find first and last completed epochs");
    if (kind == "image") {
        const auto saved = OpenCheckpoint(target, error);
        Check(bool(saved), "read saved image identity " + error);
        attempt.image_manifest = saved->Identity().dataset_manifest_json;
        gui::BindRestartReaders(attempt, {}, {}, {});
    }
    const auto start = std::chrono::steady_clock::now();
    error = CheckStudioRestart(id.run_id,from,target,attempt);
    std::cout << "restart check ms=" << milliseconds(start) << std::endl;
    Check(error.empty(), kind + " check " + error);
    auto altered = attempt;
    altered.recipe.replay_inputs.front().role = "test";
    Check(!CheckStudioRestart(id.run_id,from,target,altered).empty(), "changed role refused");
    if (c.sequence_batch.enabled) {
        auto different = attempt;
        ++different.config.sequence_batch.target_ignore_index;
        gui::BindRestartReaders(different, {}, {}, {});
        Check(CheckStudioRestart(id.run_id,from,target,different).find("settings") != std::string::npos,
              "changed target mask refused");
    }
    const auto verify_start = std::chrono::steady_clock::now();
    auto result = TrainingManager::Instance().VerifyReplay(id.run_id,from,target,[]{return false;},&attempt);
    Check(result.starts_with("Replay matched"),kind + " " + result);
    Check(RunResumeCheckpoints(folder).size()==3,"private replay preserves checkpoints");
    std::cout << kind << " " << result << " private replay ms=" << milliseconds(verify_start) << std::endl;
    // Change a byte after a successful check without changing the file stamp.
    // The private optimizer must not be launched with the old confirmation.
    const auto changed = kind=="audio" ? media/"low"/"0.wav" : kind=="image" ? media/"low"/"0.png" : path;
    const auto time = fs::last_write_time(changed);
    const auto flip = [&] {
        std::fstream file(changed, std::ios::in|std::ios::out|std::ios::binary);
        char byte = 0;
        file.read(&byte,1);
        file.seekp(0);
        file.put(static_cast<char>(byte ^ 1));
        file.close();
        Check(file.good(),"change test input");
        fs::last_write_time(changed,time);
    };
    flip();
    const auto refused = TrainingManager::Instance().VerifyReplay(id.run_id,from,target,[]{return false;},&attempt);
    flip();
    Check(refused.starts_with("Read only."),"changed source bytes refused before private training " + refused);
    Check(CheckStudioRestart(id.run_id,from,target,attempt).empty(),"restoring the file permits a fresh check");
    int polls = 0;
    auto cancelled = base;
    const auto why = IdentifyReplayInputs(cancelled,attempt.recipe,[&] { return ++polls >= 3; });
    Check(why.find("cancelled")!=std::string::npos && cancelled.dataset_manifest_json == base.dataset_manifest_json,
          "cancellation during source hashing");
    std::cout << "Passed source substitution, restore and cancellation" << std::endl;
}
