import QtQuick
import QtQuick.Controls

Button {
    id: button

    required property QtObject colors
    implicitHeight: 40
    leftPadding: 16
    rightPadding: 16

    background: Rectangle {
        implicitWidth: 100
        color: !button.enabled ? colors.border :
               button.down ? Qt.darker(colors.accent, 1.2) : colors.accent
        border.color: button.activeFocus ? colors.text : color
        border.width: button.activeFocus ? 2 : 1
        radius: 7
    }

    contentItem: Label {
        text: button.text
        font.weight: Font.DemiBold
        color: button.enabled ? colors.accentInk : colors.secondary
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
}
