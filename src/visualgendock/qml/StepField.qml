import QtQuick
import QtQuick.Controls

SpinBox {
    id: spin

    required property QtObject colors
    implicitHeight: 34
    leftPadding: 8
    rightPadding: 26

    component StepIndicator: Rectangle {
        required property string symbol
        required property bool pressed
        width: 24
        height: (spin.height - 4) / 2
        x: spin.width - width - 2
        color: pressed ? spin.colors.selection : "transparent"
        radius: 4

        Label {
            anchors.fill: parent
            text: parent.symbol
            color: spin.colors.accent
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }

    background: Rectangle {
        implicitWidth: 92
        radius: 7
        color: colors.field
        border.color: spin.activeFocus || spin.contentItem.activeFocus ? colors.accent : colors.border
    }

    up.indicator: StepIndicator {
        y: 2
        symbol: "▴"
        pressed: spin.up.pressed
    }
    down.indicator: StepIndicator {
        y: spin.height - height - 2
        symbol: "▾"
        pressed: spin.down.pressed
    }
}
