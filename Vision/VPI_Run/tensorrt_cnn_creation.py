import tensorrt as trt

def build_engine(onnx_file_path, engine_file_path):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)

    with open(onnx_file_path, "rb") as model:
        if not parser.parse(model.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

    print("Building TensorRT engine...")
    serialized_engine = builder.build_serialized_network(network, config)

    with open(engine_file_path, "wb") as f:
        f.write(serialized_engine)
    print(f"Engine saved to {engine_file_path}")


build_engine("cnn_model.onnx", "cnn_model.engine")
