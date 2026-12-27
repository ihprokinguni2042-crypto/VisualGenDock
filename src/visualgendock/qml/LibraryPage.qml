import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: library

    required property var workspace
    required property QtObject colors
    signal folderRequested()
    signal modelRequested(var model)

    readonly property var kinds: [
        {key: "", label: qsTr("All types")},
        {key: "image", label: qsTr("Image models")},
        {key: "video", label: qsTr("Video models")},
        {key: "lora", label: "LoRA"},
        {key: "vae", label: "VAE"},
        {key: "checkpoint", label: qsTr("Other checkpoints")}
    ]

    readonly property var filtered: workspace.models.filter(record => {
        const kind = kindFilter.currentValue
        const term = search.text.trim().toLowerCase()
        return (!kind || record.kind === kind) &&
               [record.name, record.family, record.path].join(" ").toLowerCase().includes(term)
    })

    ColumnLayout {
        anchors.fill: parent
        spacing: 14

        Card {
            colors: library.colors
            Layout.fillWidth: true
            contentItem: ColumnLayout {
                spacing: 11

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 10
                    Label {
                        Layout.fillWidth: true
                        text: library.workspace.modelRoot || qsTr("No model folder selected")
                        textFormat: Text.PlainText
                        color: library.colors.secondary
                        elide: Text.ElideMiddle
                        Accessible.name: qsTr("Model folder")
                    }
                    ActionButton {
                        colors: library.colors
                        text: qsTr("Rescan")
                        enabled: !!library.workspace.modelRoot && !library.workspace.scanning
                        onClicked: library.workspace.scanModels()
                    }
                    PrimaryButton {
                        colors: library.colors
                        text: qsTr("Choose model folder")
                        enabled: !library.workspace.scanning
                        onClicked: library.folderRequested()
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    StudioField {
                        colors: library.colors
                        id: search
                        Layout.fillWidth: true
                        Accessible.name: qsTr("Search models")
                        placeholderText: qsTr("Search models by name or family")
                    }
                    SelectField {
                        colors: library.colors
                        id: kindFilter
                        Accessible.name: qsTr("Filter by model type")
                        model: library.kinds
                        textRole: "label"
                        valueRole: "key"
                    }
                }
            }
        }

        Label {
            Layout.leftMargin: 2
            text: library.workspace.scanning ? qsTr("Scanning model folder…") :
                  qsTr("%1 of %2 models and add-ons").arg(library.filtered.length).arg(library.workspace.models.length)
            color: library.colors.secondary
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            model: library.filtered
            clip: true
            spacing: 8
            ScrollBar.vertical: ScrollBar {}

            delegate: Card {
                id: modelCard
                required property var modelData
                width: ListView.view.width - 12
                colors: library.colors
                padding: 13

                contentItem: RowLayout {
                    spacing: 14
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 3
                        Label {
                            Layout.fillWidth: true
                            text: modelCard.modelData.name
                            textFormat: Text.PlainText
                            color: library.colors.text
                            font.weight: Font.DemiBold
                            elide: Text.ElideMiddle
                        }
                        Label {
                            Layout.fillWidth: true
                            text: modelCard.modelData.path
                            textFormat: Text.PlainText
                            color: library.colors.secondary
                            elide: Text.ElideMiddle
                            ToolTip.text: text
                            ToolTip.visible: pathMouse.containsMouse && truncated
                            ToolTip.delay: 450
                            MouseArea {
                                id: pathMouse
                                anchors.fill: parent
                                hoverEnabled: true
                                acceptedButtons: Qt.NoButton
                            }
                        }
                    }
                    Label {
                        text: qsTr("%1 · %2").arg(modelCard.modelData.kind).arg(modelCard.modelData.family)
                        textFormat: Text.PlainText
                        color: library.colors.accent
                    }
                    ActionButton {
                        colors: library.colors
                        text: qsTr("Use in Studio")
                        visible: !!modelCard.modelData.modes && modelCard.modelData.modes.length > 0
                        onClicked: library.modelRequested(modelCard.modelData)
                    }
                }
            }

            Label {
                anchors.centerIn: parent
                width: Math.min(parent.width - 40, 470)
                visible: library.filtered.length === 0 && !library.workspace.scanning
                text: !library.workspace.modelRoot ? qsTr("Choose a folder containing your local model files.") :
                      library.workspace.models.length ? qsTr("No models match this search.") :
                      qsTr("No supported models or add-ons were found in this folder.")
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                color: library.colors.secondary
            }
        }
    }
}
