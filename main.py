import cv2
import numpy as np
import face_recognition
import os
path='img'
img = []
className= []
mylist = os.listdir(path)
print(mylist)
for cl in mylist:
    curt=cv2.imread(f'{path}/{cl}')
    img.append(curt)
    className.append(os.path.splitext(cl)[0])
print(className)
def findencoding(img):
    ecodelist = []
    for im in img:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(im)[0]
        ecodelist.append(encode)
    return ecodelist


encodelistK = findencoding(img)
print('ecoding complete')

cap= cv2.VideoCapture(0)

while True:
    succe , im = cap.read()
    imgs = cv2.resize(im,(0,0),None,0.25,0.25)
    imgs = cv2.cvtColor(imgs, cv2.COLOR_BGR2RGB)
    facescur= face_recognition.face_locations(imgs)
    encodecur = face_recognition.face_encodings(imgs,facescur)

    for encodeface, faceloc in zip(encodecur,facescur):
         matches = face_recognition.compare_faces(encodelistK,encodeface)
         facedis = face_recognition.face_distance(encodelistK,encodeface)
         print(facedis)
         matchIndex = np.argmin(facedis)

         if matches[matchIndex]:
             name= className[matchIndex].upper() 
             if name == "bill gates":
                  name = "Bill Gates"
                  print(name)
             y1,x2,y2,x1 = faceloc
             y1,x2,y2,x1 = y1*4,x2*4,y2*4,x1*4
             cv2.rectangle(im,(x1,y1),(x2,y2),(0,255,0),2)
             cv2.rectangle(im,(x1,y2-25),(x2,y2),(0,255,0),cv2.FILLED)
             cv2.putText(im,name,(x1+6,y2-6),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),2)
    cv2.imshow('test',im)
    cv2.waitKey(1)


    
# facl= face_recognition.face_locations(imgTuugu)[0]
# enc_tuuguu= face_recognition.face_encodings(imgTuugu)[0]
# cv2.rectangle(imgTuugu,(facl[3],facl[0]),(facl[1],facl[2]),(255,0,255),2)
# facl_test= face_recognition.face_locations(imgtest)[0]
# enc_test= face_recognition.face_encodings(imgtest)[0]
# cv2.rectangle(imgtest,(facl_test[3],facl_test[0]),(facl_test[1],facl_test[2]),(255,0,255),2)
# rec=face_recognition.compare_faces([enc_tuuguu],enc_test)
# dec=face_recognition.face_distance([enc_tuuguu],enc_test)