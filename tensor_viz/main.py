from tensor_viz.ui import TensorViewerApp


def main():
    app = TensorViewerApp()
    app.server.start()


if __name__ == "__main__":
    main()
