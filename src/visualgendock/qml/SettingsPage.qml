import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: settings

    required property var workspace
    required property QtObject colors
    signal outputFolderRequested()

    function memory(bytes) {
        if (typeof bytes !== "number")
            return qsTr("Unknown")
        return qsTr("%1 GiB").arg((bytes / 1073741824).toFixed(1))
    }

    function recommendedDevice() {
        const resources = workspace.resources
        if (resources.recommended_device === "cpu")
            return "CPU"
        const usableDevice = (resources.devices || []).find(device => device.usable)
        return usableDevice && usableDevice.kind === "rocm" ? "ROCm" :
               (resources.recommended_device || "").toUpperCase()
    }

    ScrollView {
        id: scroll
        anchors.fill: parent
        contentWidth: availableWidth
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

        ColumnLayout {
            width: scroll.availableWidth
            spacing: 14

            Card {
                Layout.fillWidth: true
                colors: settings.colors
                contentItem: ColumnLayout {
                    spacing: 10
                    Label {
                        text: qsTr("Appearance")
                        color: settings.colors.text
                        font.pixelSize: 18
                        font.weight: Font.DemiBold
                    }

                    RowLayout {
                        RadioButton {
                            text: qsTr("Dark")
                            checked: settings.workspace.theme === "dark"
                            onClicked: settings.workspace.setTheme("dark")
                        }
                        RadioButton {
                            text: qsTr("Light")
                            checked: settings.workspace.theme === "light"
                            onClicked: settings.workspace.setTheme("light")
                        }
                    }
                    Switch {
                        text: qsTr("Animate the empty preview")
                        checked: settings.workspace.wallpaperMotion
                        onToggled: settings.workspace.setWallpaperMotion(checked)
                    }
                }
            }

            Card {
                Layout.fillWidth: true
                colors: settings.colors
                contentItem: ColumnLayout {
                    spacing: 10
                    Label {
                        text: qsTr("Output location")
                        color: settings.colors.text
                        font.pixelSize: 18
                        font.weight: Font.DemiBold
                    }
                    Label {
                        Layout.fillWidth: true
                        text: settings.workspace.outputRoot
                        textFormat: Text.PlainText
                        color: settings.colors.secondary
                        wrapMode: Text.WrapAnywhere
                    }
                    RowLayout {
                        ActionButton {
                            colors: settings.colors
                            text: qsTr("Change folder")
                            onClicked: settings.outputFolderRequested()
                        }
                        ActionButton {
                            colors: settings.colors
                            text: qsTr("Open folder")
                            onClicked: settings.workspace.openOutputFolder()
                        }
                    }
                }
            }

            Card {
                Layout.fillWidth: true
                colors: settings.colors
                contentItem: ColumnLayout {
                    spacing: 11
                    RowLayout {
                        Layout.fillWidth: true
                        Label {
                            Layout.fillWidth: true
                            text: qsTr("System resources")
                            color: settings.colors.text
                            font.pixelSize: 18
                            font.weight: Font.DemiBold
                        }
                        ActionButton {
                            colors: settings.colors
                            text: settings.workspace.probing ? qsTr("Detecting…") : qsTr("Refresh")
                            enabled: !settings.workspace.probing
                            onClicked: settings.workspace.refreshResources()
                        }
                    }

                    GridLayout {
                        Layout.fillWidth: true
                        visible: !!settings.workspace.resources.cpu
                        columns: 2
                        columnSpacing: 24
                        rowSpacing: 8

                        Label { text: "CPU"; color: settings.colors.secondary }
                        Label {
                            Layout.fillWidth: true
                            text: qsTr("%1 · %2 threads").arg(settings.workspace.resources.cpu || "")
                                                    .arg(settings.workspace.resources.cpu_threads || 0)
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                        }
                        Label { text: qsTr("System memory"); color: settings.colors.secondary }
                        Label {
                            text: qsTr("%1 free of %2").arg(settings.memory(settings.workspace.resources.ram_available))
                                                      .arg(settings.memory(settings.workspace.resources.ram_total))
                        }
                        Label { text: qsTr("Recommended device"); color: settings.colors.secondary }
                        Label {
                            text: settings.recommendedDevice()
                            color: settings.colors.accent
                        }
                        Label { text: "FFmpeg"; color: settings.colors.secondary }
                        Label {
                            text: settings.workspace.resources.ffmpeg ? qsTr("Available") : qsTr("Unavailable")
                            color: settings.workspace.resources.ffmpeg ? settings.colors.good : settings.colors.danger
                        }
                    }

                    Repeater {
                        model: settings.workspace.resources.devices || []
                        delegate: Label {
                            required property var modelData
                            Layout.fillWidth: true
                            text: qsTr("%1 · %2 · %3 free of %4%5")
                                  .arg(modelData.kind.toUpperCase()).arg(modelData.name)
                                  .arg(settings.memory(modelData.vram_free)).arg(settings.memory(modelData.vram_total))
                                  .arg(modelData.usable === false ? qsTr(" · Unavailable to PyTorch") : "")
                            textFormat: Text.PlainText
                            color: settings.colors.secondary
                            wrapMode: Text.Wrap
                        }
                    }

                    Label {
                        visible: !settings.workspace.probing && !settings.workspace.resources.cpu
                        text: qsTr("Resource information is unavailable.")
                        color: settings.colors.secondary
                    }
                }
            }
        }
    }
}
