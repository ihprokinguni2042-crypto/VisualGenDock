import QtQuick
import QtQuick.Controls

TextField {
    id: field

    required property QtObject colors
    implicitHeight: 34
    padding: 8

    background: Rectangle {
        implicitWidth: 100
        radius: 7
        color: colors.field
        border.color: field.activeFocus ? colors.accent : colors.border
    }
}
