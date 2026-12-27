import QtQuick
import QtQuick.Controls

Pane {
    id: card

    required property QtObject colors
    property bool illuminated: false

    padding: 18
    background: Rectangle {
        color: colors.surface
        border.color: card.illuminated ? colors.sapphire : colors.border
        radius: 12

        Rectangle {
            visible: card.illuminated
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.top: parent.top
            width: Math.round(parent.width * 0.68)
            height: 1
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0; color: colors.sapphire }
                GradientStop { position: 0.5; color: colors.accent }
                GradientStop { position: 1; color: colors.sapphire }
            }
        }
    }
}
