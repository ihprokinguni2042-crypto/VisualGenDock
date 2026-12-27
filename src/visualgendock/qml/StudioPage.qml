import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

Item {
    id: studio
    objectName: "studioPage"

    required property var workspace
    required property QtObject colors
    signal libraryRequested()
    signal exportRequested(var asset)

    readonly property var modes: [
        {key: "txt2img", name: qsTr("Text to image")},
        {key: "img2img", name: qsTr("Image to image")},
        {key: "inpaint", name: qsTr("Inpaint")},
        {key: "txt2vid", name: qsTr("Text to video")},
        {key: "img2vid", name: qsTr("Image to video")}
    ]
    readonly property string mode: modePicker.currentValue || "txt2img"
    readonly property bool videoMode: mode === "txt2vid" || mode === "img2vid"
    readonly property bool needsImage: mode === "img2img" || mode === "img2vid" || mode === "inpaint"
    readonly property var matchingModels: workspace.models.filter(record => record.modes && record.modes.includes(mode))
    readonly property var activeModel: matchingModels[modelPicker.currentIndex] || null
    readonly property string family: activeModel ? activeModel.family : ""
    readonly property bool svd: family === "stable-video-diffusion"
    readonly property var loras: matchingAddons("lora")
    readonly property var vaes: matchingAddons("vae")
    readonly property var latestAsset: workspace.assets.length ? workspace.assets[0] : null

    property string chosenModel: ""
    property string imagePath: ""
    property string maskPath: ""
    property bool advanced: false

    function matchingAddons(kind) {
        const none = {path: "", name: qsTr("None")}
        return [none].concat(workspace.models.filter(record =>
            record.kind === kind && (record.family === family || record.family === "unknown")
        ))
    }

    function selectModel(path, requestedMode) {
        const modeIndex = modes.findIndex(entry => entry.key === requestedMode)
        if (modeIndex >= 0) {
            modePicker.currentIndex = modeIndex
            chosenModel = path
        }
    }

    function resetFamilyDefaults() {
        if (family === "")
            return
        const size = {
            sd: [512, 512],
            sdxl: [1024, 1024],
            flux: [1024, 1024],
            wan: [832, 480],
            cogvideox: [720, 480],
            "stable-video-diffusion": [1024, 576]
        }[family]
        if (size) {
            imageWidth.value = size[0]
            imageHeight.value = size[1]
        }
        frameCount.value = family === "stable-video-diffusion" ? 14 : 17
        fps.value = family === "stable-video-diffusion" ? 7 : 12
        guidance.text = family === "flux" ? "3.5" : "7.5"
        loraPicker.currentIndex = 0
        vaePicker.currentIndex = 0
    }
    onFamilyChanged: Qt.callLater(resetFamilyDefaults)

    function queueGeneration() {
        workspace.submit({
            mode: mode,
            model: activeModel ? activeModel.path : "",
            prompt: svd ? "" : promptEditor.text,
            negative_prompt: svd ? "" : negativePrompt.text,
            width: imageWidth.value,
            height: imageHeight.value,
            steps: steps.value,
            seed: seedInput.text,
            image: imagePath,
            mask: maskPath,
            lora: loraPicker.currentValue || "",
            lora_scale: Number(loraScale.text),
            vae: vaePicker.currentValue || "",
            guidance_scale: Number(guidance.text),
            strength: Number(strength.text),
            frames: frameCount.value,
            fps: fps.value,
            offload: videoMode ? videoOffload.currentValue : offload.checked
        })
    }

    FileDialog {
        id: imageDialog
        title: qsTr("Choose an input image")
        nameFilters: [qsTr("Images (*.png *.jpg *.jpeg *.webp)"), qsTr("All files (*)")]
        onAccepted: studio.imagePath = studio.workspace.localPath(selectedFile)
    }
    FileDialog {
        id: maskDialog
        title: qsTr("Choose an inpainting mask")
        nameFilters: [qsTr("Images (*.png *.jpg *.jpeg *.webp)"), qsTr("All files (*)")]
        onAccepted: studio.maskPath = studio.workspace.localPath(selectedFile)
    }
    Shortcut {
        sequence: "Ctrl+Return"
        enabled: studio.visible && runButton.enabled
        onActivated: studio.queueGeneration()
    }

    ScrollView {
        id: scroll
        anchors.fill: parent
        contentWidth: availableWidth
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

        GridLayout {
            width: scroll.availableWidth
            columns: width >= 900 ? 2 : 1
            columnSpacing: 16
            rowSpacing: 16

            Card {
                colors: studio.colors
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                Layout.minimumWidth: 0
                Layout.preferredWidth: 520

                contentItem: ColumnLayout {
                    spacing: 11

                    Label {
                        text: qsTr("Generate")
                        color: studio.colors.text
                        font.pixelSize: 18
                        font.weight: Font.DemiBold
                    }

                    Label { text: qsTr("Mode"); color: studio.colors.secondary }
                    SelectField {
                        colors: studio.colors
                        id: modePicker
                        Layout.fillWidth: true
                        Accessible.name: qsTr("Mode")
                        model: studio.modes
                        textRole: "name"
                        valueRole: "key"
                        onActivated: studio.chosenModel = ""
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        Label {
                            Layout.fillWidth: true
                            text: qsTr("Model")
                            color: studio.colors.secondary
                        }
                        ActionButton {
                            colors: studio.colors
                            text: qsTr("Model library")
                            onClicked: studio.libraryRequested()
                        }
                    }
                    SelectField {
                        colors: studio.colors
                        id: modelPicker
                        Layout.fillWidth: true
                        Accessible.name: qsTr("Model")
                        enabled: count > 0
                        model: studio.matchingModels
                        textRole: "name"
                        valueRole: "path"
                        displayText: count ? currentText : qsTr("No matching local model")
                        currentIndex: {
                            const index = studio.matchingModels.findIndex(record => record.path === studio.chosenModel)
                            return index >= 0 ? index : count > 0 ? 0 : -1
                        }
                        onActivated: studio.chosenModel = currentValue
                    }

                    Label {
                        visible: !studio.svd
                        text: qsTr("Prompt")
                        color: studio.colors.secondary
                    }
                    ScrollView {
                        visible: !studio.svd
                        Layout.fillWidth: true
                        Layout.preferredHeight: 100
                        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                        TextArea {
                            id: promptEditor
                            objectName: "generationPrompt"
                            Accessible.name: qsTr("Prompt")
                            placeholderText: qsTr("Describe what you want to generate")
                            wrapMode: TextEdit.Wrap
                            background: Rectangle {
                                color: studio.colors.field
                                border.color: promptEditor.activeFocus ? studio.colors.accent : studio.colors.border
                                radius: 7
                            }
                        }
                    }

                    RowLayout {
                        visible: studio.needsImage
                        Layout.fillWidth: true
                        ActionButton {
                            colors: studio.colors
                            text: qsTr("Choose input image")
                            onClicked: imageDialog.open()
                        }
                        Label {
                            Layout.fillWidth: true
                            text: studio.imagePath ? studio.workspace.fileName(studio.imagePath) : qsTr("No image selected")
                            color: studio.colors.secondary
                            textFormat: Text.PlainText
                            elide: Text.ElideMiddle
                        }
                    }

                    RowLayout {
                        visible: studio.mode === "inpaint"
                        Layout.fillWidth: true
                        ActionButton {
                            colors: studio.colors
                            text: qsTr("Choose mask")
                            onClicked: maskDialog.open()
                        }
                        Label {
                            Layout.fillWidth: true
                            text: studio.maskPath ? studio.workspace.fileName(studio.maskPath) : qsTr("No mask selected")
                            color: studio.colors.secondary
                            textFormat: Text.PlainText
                            elide: Text.ElideMiddle
                        }
                    }

                    GridLayout {
                        Layout.fillWidth: true
                        columns: 3
                        columnSpacing: 10
                        rowSpacing: 5
                        Label { text: qsTr("Width"); color: studio.colors.secondary }
                        Label { text: qsTr("Height"); color: studio.colors.secondary }
                        Label { text: qsTr("Steps"); color: studio.colors.secondary }
                        StepField {
                            colors: studio.colors
                            id: imageWidth
                            Layout.fillWidth: true
                            Accessible.name: qsTr("Width in pixels")
                            from: 64
                            to: studio.videoMode ? 2048 : 4096
                            stepSize: studio.family === "flux" || studio.family === "wan" ? 16 : 8
                            value: 512
                            editable: true
                        }
                        StepField {
                            colors: studio.colors
                            id: imageHeight
                            Layout.fillWidth: true
                            Accessible.name: qsTr("Height in pixels")
                            from: 64
                            to: imageWidth.to
                            stepSize: imageWidth.stepSize
                            value: 512
                            editable: true
                        }
                        StepField {
                            colors: studio.colors
                            id: steps
                            Layout.fillWidth: true
                            Accessible.name: qsTr("Denoising steps")
                            from: 1
                            to: studio.videoMode ? 200 : 150
                            value: 30
                            editable: true
                        }
                    }

                    GridLayout {
                        visible: studio.videoMode
                        Layout.fillWidth: true
                        columns: 2
                        columnSpacing: 10
                        rowSpacing: 5
                        Label { text: qsTr("Frames"); color: studio.colors.secondary }
                        Label { text: qsTr("Frames per second"); color: studio.colors.secondary }
                        StepField {
                            colors: studio.colors
                            id: frameCount
                            Layout.fillWidth: true
                            Accessible.name: qsTr("Video frames")
                            from: studio.svd ? 2 : 5
                            to: studio.svd ? 25 : studio.family === "cogvideox" ? 49 : 257
                            stepSize: studio.svd ? 1 : 4
                            value: 17
                            editable: true
                        }
                        StepField {
                            colors: studio.colors
                            id: fps
                            Layout.fillWidth: true
                            Accessible.name: qsTr("Frames per second")
                            from: 1
                            to: 60
                            value: 12
                            editable: true
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        Label {
                            text: qsTr("Seed")
                            color: studio.colors.secondary
                        }
                        StudioField {
                            colors: studio.colors
                            id: seedInput
                            Layout.fillWidth: true
                            Accessible.name: qsTr("Seed")
                            placeholderText: qsTr("Random")
                            maximumLength: 19
                            inputMethodHints: Qt.ImhFormattedNumbersOnly
                        }
                        CheckBox {
                            id: offload
                            visible: !studio.videoMode
                            text: qsTr("CPU offload")
                            ToolTip.text: qsTr("Move supported pipeline components to the CPU between GPU operations.")
                            ToolTip.visible: hovered
                            ToolTip.delay: 400
                        }
                        Label {
                            visible: studio.videoMode
                            text: qsTr("CPU offload")
                            color: studio.colors.secondary
                        }
                        SelectField {
                            id: videoOffload
                            visible: studio.videoMode
                            colors: studio.colors
                            Accessible.name: qsTr("Video CPU offload")
                            textRole: "label"
                            valueRole: "key"
                            model: [
                                {key: "auto", label: qsTr("Auto")},
                                {key: "none", label: qsTr("Disabled")},
                                {key: "model", label: qsTr("Model")},
                                {key: "sequential", label: qsTr("Sequential")}
                            ]
                        }
                    }

                    ActionButton {
                        colors: studio.colors
                        Layout.alignment: Qt.AlignLeft
                        text: studio.advanced ? qsTr("Hide advanced settings") : qsTr("Advanced settings")
                        visible: !studio.svd
                        onClicked: studio.advanced = !studio.advanced
                    }

                    ColumnLayout {
                        visible: studio.advanced && !studio.svd
                        Layout.fillWidth: true
                        spacing: 8

                        Label { text: qsTr("Negative prompt"); color: studio.colors.secondary }
                        StudioField {
                            colors: studio.colors
                            id: negativePrompt
                            Layout.fillWidth: true
                            Accessible.name: qsTr("Negative prompt")
                            placeholderText: qsTr("What to avoid")
                        }

                        GridLayout {
                            visible: !studio.videoMode
                            Layout.fillWidth: true
                            columns: 2
                            rowSpacing: 6
                            columnSpacing: 10
                            Label { text: qsTr("Guidance"); color: studio.colors.secondary }
                            StudioField {
                                colors: studio.colors
                                id: guidance
                                Layout.fillWidth: true
                                Accessible.name: qsTr("Guidance scale")
                                text: "7.5"
                                validator: DoubleValidator { bottom: 0; top: 30; locale: "C" }
                            }
                            Label {
                                visible: studio.mode === "img2img" || studio.mode === "inpaint"
                                text: qsTr("Strength")
                                color: studio.colors.secondary
                            }
                            StudioField {
                                colors: studio.colors
                                id: strength
                                visible: studio.mode === "img2img" || studio.mode === "inpaint"
                                Layout.fillWidth: true
                                Accessible.name: qsTr("Image strength")
                                text: "0.75"
                                validator: DoubleValidator { bottom: 0.001; top: 1; locale: "C" }
                            }
                            Label { text: "LoRA"; color: studio.colors.secondary }
                            SelectField {
                                colors: studio.colors
                                id: loraPicker
                                Layout.fillWidth: true
                                Accessible.name: qsTr("LoRA")
                                model: studio.loras
                                textRole: "name"
                                valueRole: "path"
                            }
                            Label {
                                visible: !!loraPicker.currentValue
                                text: qsTr("LoRA scale")
                                color: studio.colors.secondary
                            }
                            StudioField {
                                colors: studio.colors
                                id: loraScale
                                visible: !!loraPicker.currentValue
                                Layout.fillWidth: true
                                Accessible.name: qsTr("LoRA scale")
                                text: "1.0"
                                validator: DoubleValidator { bottom: 0; top: 2; locale: "C" }
                            }
                            Label { text: "VAE"; color: studio.colors.secondary }
                            SelectField {
                                colors: studio.colors
                                id: vaePicker
                                Layout.fillWidth: true
                                Accessible.name: qsTr("VAE")
                                model: studio.vaes
                                textRole: "name"
                                valueRole: "path"
                            }
                        }
                    }

                    PrimaryButton {
                        id: runButton
                        Layout.fillWidth: true
                        Layout.topMargin: 5
                        colors: studio.colors
                        text: qsTr("Queue generation")
                        enabled: !!studio.activeModel
                                 && (studio.videoMode || guidance.acceptableInput)
                                 && (studio.mode !== "img2img" && studio.mode !== "inpaint" || strength.acceptableInput)
                                 && (!loraPicker.currentValue || loraScale.acceptableInput)
                        onClicked: studio.queueGeneration()
                    }
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                Layout.minimumWidth: 0
                Layout.preferredWidth: 600
                spacing: 16

                Card {
                    colors: studio.colors
                    illuminated: true
                    Layout.fillWidth: true
                    contentItem: ColumnLayout {
                        spacing: 10

                        RowLayout {
                            Layout.fillWidth: true
                            Label {
                                Layout.fillWidth: true
                                text: qsTr("Latest output")
                                color: studio.colors.text
                                font.pixelSize: 18
                                font.weight: Font.DemiBold
                            }
                            ActionButton {
                                colors: studio.colors
                                text: qsTr("Export")
                                enabled: studio.latestAsset !== null && !studio.workspace.exporting
                                onClicked: studio.exportRequested(studio.latestAsset)
                            }
                        }

                        Preview {
                            Layout.fillWidth: true
                            Layout.preferredHeight: studio.width >= 900 ? 399 : 300
                            colors: studio.colors
                            asset: studio.latestAsset
                            showWallpaper: studio.visible
                            animateWallpaper: studio.workspace.wallpaperMotion &&
                                              studio.workspace.activeJobs.length === 0
                        }
                    }
                }

                Card {
                    colors: studio.colors
                    Layout.fillWidth: true

                    contentItem: ColumnLayout {
                        spacing: 13
                        Label {
                            text: qsTr("Generation queue")
                            color: studio.colors.text
                            font.pixelSize: 18
                            font.weight: Font.DemiBold
                        }
                        Label {
                            visible: studio.workspace.activeJobs.length === 0
                            text: qsTr("No jobs in progress")
                            color: studio.colors.secondary
                        }

                        Repeater {
                            model: studio.workspace.activeJobs
                            delegate: ColumnLayout {
                                required property var modelData
                                Layout.fillWidth: true
                                spacing: 5

                                RowLayout {
                                    Layout.fillWidth: true
                                    Label {
                                        Layout.fillWidth: true
                                        text: modelData.prompt || studio.workspace.fileName(modelData.model)
                                        textFormat: Text.PlainText
                                        elide: Text.ElideRight
                                        font.weight: Font.DemiBold
                                        color: studio.colors.text
                                    }
                                    Label {
                                        text: qsTr("%1%").arg(modelData.progress)
                                        color: studio.colors.accent
                                    }
                                    ActionButton {
                                        colors: studio.colors
                                        text: qsTr("Cancel")
                                        enabled: modelData.status !== "cancelling"
                                        onClicked: studio.workspace.cancel(modelData.id)
                                    }
                                }

                                ProgressBar {
                                    id: jobProgress
                                    Layout.fillWidth: true
                                    Accessible.name: qsTr("Generation progress")
                                    padding: 0
                                    to: 100
                                    value: modelData.progress
                                    background: Rectangle {
                                        implicitHeight: 7
                                        color: studio.colors.field
                                        radius: 4
                                    }
                                    contentItem: Item {
                                        implicitHeight: 7
                                        Rectangle {
                                            width: jobProgress.visualPosition * parent.width
                                            height: parent.height
                                            color: studio.colors.accent
                                            radius: 4
                                        }
                                    }
                                }

                                Label {
                                    Layout.fillWidth: true
                                    text: modelData.message || modelData.status
                                    textFormat: Text.PlainText
                                    elide: Text.ElideRight
                                    color: studio.colors.secondary
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
