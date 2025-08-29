import cv2
import numpy as np
import face_recognition
imgTuugu= face_recognition.load_image_file('img/tuuguu.jpg')
imgTuugu=cv2.cvtColor(imgTuugu,cv2.COLOR_BGR2RGB)
imgtest= face_recognition.load_image_file('img/test2.jpg')
imgtest=cv2.cvtColor(imgtest,cv2.COLOR_BGR2RGB)

facl= face_recognition.face_locations(imgTuugu)[0]
enc_tuuguu= face_recognition.face_encodings(imgTuugu)[0]
cv2.rectangle(imgTuugu,(facl[3],facl[0]),(facl[1],facl[2]),(255,0,255),2)
facl_test= face_recognition.face_locations(imgtest)[0]
enc_test= face_recognition.face_encodings(imgtest)[0]
cv2.rectangle(imgtest,(facl_test[3],facl_test[0]),(facl_test[1],facl_test[2]),(255,0,255),2)
rec=face_recognition.compare_faces([enc_tuuguu],enc_test)
dec=face_recognition.face_distance([enc_tuuguu],enc_test)
print(rec,dec)
cv2.putText(imgtest,f'{rec} {round(dec[0],2)}',(50,50),cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255),2)

cv2.imshow('Tuuguu', imgTuugu)
cv2.imshow('test', imgtest)
cv2.waitKey(0)